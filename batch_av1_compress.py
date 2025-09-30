#!/usr/bin/env python3
"""Batch AV1 compressor

Recursively walks a source directory (specified via --dir, or current working directory if omitted) and for every
.mp4 (or configured extension) file creates an AV1 re-encoded .mkv in an
output tree rooted at --outdir, preserving the relative directory structure.

Example:
    Source:  /media/video/Wife/2025/Trip/clip1.mp4
    Outdir:  /media/video/Wife/compressed
    Output:  /media/video/Wife/compressed/2025/Trip/clip1.mkv

If --outdir is omitted, a directory named 'compressed' will be created *inside*
the source root and used as the output root (backwards-compatible default).

Default command (expanded with variables):

ffmpeg -i INPUT \
  -map 0:v:0 -map 0:a:0 \
  -c:v libsvtav1 -pix_fmt yuv420p10le -preset {preset} -crf {crf} \
  -svtav1-params enable-qm=1:enable-restoration=1:scd=1 \
  -color_primaries bt2020 -color_trc arib-std-b67 -colorspace bt2020nc \
  -c:a libopus -b:a {audio_bitrate} \
  -map_metadata -1 \
  OUTPUT

Usage examples:
    python batch_av1_compress.py --dir /path/to/videos               # outputs to /path/to/videos/compressed
    python batch_av1_compress.py --dir /path/to/videos --outdir /different/drive/av1
    python batch_av1_compress.py --dir ~/videos --dry-run
    python batch_av1_compress.py --dir ~/videos --crf 30 --preset 4 --audio-bitrate 80k
    python batch_av1_compress.py --dir ~/videos --max-workers 2      # parallel (heavy CPU)

Notes:
 - Requires ffmpeg compiled with libsvtav1 and libopus.
 - Skips files if output already exists (treats as converted) unless --overwrite/--reconvert.
 - Uses atomic write: encodes to .part then renames to final .mkv to avoid zero-byte partials.
 - On reruns, zero-byte or .part leftovers are re-encoded.
 - MP4s without an audio stream will drop the -map 0:a:0 mapping automatically.
 - Only standard library used.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import shlex
import time


@dataclass
class JobResult:
    source: Path
    output: Path
    skipped: bool
    reason: str = ""
    returncode: Optional[int] = None
    duration_s: Optional[float] = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Recursively compress video files to AV1 (SVT-AV1) with mirrored output tree.")
    p.add_argument("--dir", type=Path, default=Path.cwd(), help="Source root directory to scan for input files (default: current directory)")
    p.add_argument("--outdir", type=Path, help="Root directory to place compressed outputs (default: <dir>/compressed)")
    p.add_argument("--crf", default=28, type=int, help="CRF value (lower = higher quality). Default: 28")
    p.add_argument("--preset", default=5, type=int, help="SVT-AV1 preset (0=slowest/best .. 13=fastest). Default: 5")
    p.add_argument("--audio-bitrate", default="96k", help="Audio bitrate for Opus (e.g. 96k). Default: 96k")
    p.add_argument("--max-workers", type=int, default=1, help="Parallel jobs (risk: heavy CPU). Default: 1")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs (force run)")
    p.add_argument("--reconvert", action="store_true", help="Force re-conversion even if output exists (ignores timestamp)")
    p.add_argument("--dry-run", action="store_true", help="Show commands without executing")
    p.add_argument("--include-hidden", action="store_true", help="Process files in hidden directories")
    p.add_argument("--extensions", default=".mp4", help="Comma-separated list of extensions to treat as sources (default: .mp4)")
    p.add_argument("--print-ffmpeg", action="store_true", help="Print full ffmpeg command lines as they run")
    return p.parse_args()


def find_sources(src_root: Path, extensions: List[str], include_hidden: bool) -> List[Path]:
    exts = {e.lower().strip() for e in extensions if e.strip()}
    sources: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(src_root):
        dp = Path(dirpath)
        if not include_hidden:
            parts = dp.relative_to(src_root).parts if dp != src_root else ()
            if any(part.startswith('.') for part in parts):
                continue
        for fn in filenames:
            if fn.startswith('.') and not include_hidden:
                continue
            if any(fn.lower().endswith(ext) for ext in exts):
                sources.append(dp / fn)
    return sorted(sources)


def has_audio_stream(path: Path) -> bool:
    # Quick ffprobe check; suppress output. Returns True if an audio stream exists.
    try:
        result = subprocess.run([
            'ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index', '-of', 'csv=p=0', str(path)
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        return bool(result.stdout.strip())
    except FileNotFoundError:
        print("ffprobe not found in PATH. Install ffmpeg.", file=sys.stderr)
        return False


def build_ffmpeg_cmd(src: Path, dst: Path, args: argparse.Namespace, include_audio: bool) -> List[str]:
    # Base command template; we construct as list to avoid shell quoting issues.
    overwrite = args.overwrite or args.reconvert
    cmd = [
        'ffmpeg', '-hide_banner', '-y' if overwrite else '-n',
        '-i', str(src),
        '-map', '0:v:0'
    ]
    if include_audio:
        cmd += ['-map', '0:a:0']
    # Video encoding options
    cmd += [
        '-c:v', 'libsvtav1',
        '-pix_fmt', 'yuv420p10le',
        '-preset', str(args.preset),
        '-crf', str(args.crf),
        '-svtav1-params', 'enable-qm=1:enable-restoration=1:scd=1',
        '-color_primaries', 'bt2020', '-color_trc', 'arib-std-b67', '-colorspace', 'bt2020nc'
    ]
    # Audio
    if include_audio:
        cmd += ['-c:a', 'libopus', '-b:a', args.audio_bitrate]
    # Metadata removal
    cmd += ['-map_metadata', '-1']
    # Output path (ensure parent exists earlier)
    cmd.append(str(dst))
    return cmd


def process_one(src: Path, rel_parent: Path, out_root: Path, args: argparse.Namespace) -> JobResult:
    # Mirror relative directory structure beneath out_root
    comp_dir = out_root / rel_parent
    comp_dir.mkdir(parents=True, exist_ok=True)
    final_dst = comp_dir / (src.stem + '.mkv')
    # Place the '.part' marker before the container extension so ffmpeg can still infer format
    # e.g. output.part.mkv (NOT output.mkv.part which broke format detection)
    temp_dst = final_dst.parent / f"{final_dst.stem}.part{final_dst.suffix}"

    # Skip if final exists and not forcing reconvert/overwrite; ensure not zero-byte
    if final_dst.exists() and not (args.overwrite or args.reconvert):
        try:
            if final_dst.stat().st_size > 0:
                return JobResult(src, final_dst, skipped=True, reason='already-converted')
            else:
                # zero-byte -> remove and proceed
                final_dst.unlink()
        except OSError:
            pass

    # Remove stale temp file
    if temp_dst.exists():
        try:
            temp_dst.unlink()
        except OSError:
            pass

    include_audio = has_audio_stream(src)
    cmd = build_ffmpeg_cmd(src, temp_dst, args, include_audio)

    if args.dry_run:
        print('[DRY] ', ' '.join(shlex.quote(c) for c in cmd), '->', final_dst)
        return JobResult(src, final_dst, skipped=True, reason='dry-run')

    if args.print_ffmpeg:
        print('RUN   ', ' '.join(shlex.quote(c) for c in cmd))

    start = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dur = time.time() - start

    if proc.returncode != 0:
        reason = 'ffmpeg-failed'
        if (not (args.overwrite or args.reconvert)) and 'File exists' in proc.stdout:
            reason = 'exists (no overwrite)'
        log_path = final_dst.with_suffix('.log')
        try:
            log_path.write_text(proc.stdout)
        except Exception:
            pass
        return JobResult(src, final_dst, skipped=True, reason=reason, returncode=proc.returncode, duration_s=dur)

    # Validate temp file non-zero then atomic rename
    try:
        if temp_dst.stat().st_size <= 0:
            temp_dst.unlink(missing_ok=True) if hasattr(temp_dst, 'missing_ok') else None
            return JobResult(src, final_dst, skipped=True, reason='empty-output', returncode=1, duration_s=dur)
    except OSError:
        return JobResult(src, final_dst, skipped=True, reason='missing-temp-output', returncode=1, duration_s=dur)

    try:
        os.replace(temp_dst, final_dst)
    except OSError as e:
        return JobResult(src, final_dst, skipped=True, reason=f'rename-failed:{e.__class__.__name__}', returncode=1, duration_s=dur)

    return JobResult(src, final_dst, skipped=False, reason='encoded', returncode=0, duration_s=dur)


def main() -> int:
    args = parse_args()
    src_root: Path = args.dir
    out_root: Path = args.outdir if args.outdir else (src_root / 'compressed')

    extensions = [e if e.startswith('.') else f'.{e}' for e in args.extensions.split(',')]

    if not src_root.exists():
        print(f"Source path does not exist: {src_root}", file=sys.stderr)
        return 1
    if src_root.is_file():
        print(f"--dir must be a directory: {src_root}", file=sys.stderr)
        return 1

    out_root.mkdir(parents=True, exist_ok=True)

    sources = find_sources(src_root, extensions, args.include_hidden)
    if not sources:
        print("No source files found.")
        return 0

    print(f"Discovered {len(sources)} source file(s) under {src_root}. Output root: {out_root}\nStarting compression (workers={args.max_workers}).")

    results: List[JobResult] = []
    if args.max_workers > 1:
        with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            future_map = {ex.submit(process_one, s, s.parent.relative_to(src_root), out_root, args): s for s in sources}
            for fut in as_completed(future_map):
                res = fut.result()
                results.append(res)
                status = 'SKIP' if res.skipped else 'DONE'
                note = res.reason
                if res.duration_s is not None and not res.skipped:
                    note += f" ({res.duration_s:.1f}s)"
                print(f"[{status}] {res.source} -> {res.output} : {note}")
    else:
        for s in sources:
            res = process_one(s, s.parent.relative_to(src_root), out_root, args)
            results.append(res)
            status = 'SKIP' if res.skipped else 'DONE'
            note = res.reason
            if res.duration_s is not None and not res.skipped:
                note += f" ({res.duration_s:.1f}s)"
            print(f"[{status}] {res.source} -> {res.output} : {note}")

    encoded = sum(1 for r in results if not r.skipped)
    skipped = len(results) - encoded
    failures = sum(1 for r in results if r.returncode not in (0, None))

    print(f"Summary: encoded={encoded} skipped={skipped} failures={failures}")
    return 0 if failures == 0 else 2


if __name__ == '__main__':
    raise SystemExit(main())
