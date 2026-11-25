"""Stage 1: lecture videos -> mp3.

Fixes over the original video_to_mp3.py:
  * output is derived from the ffmpeg-friendly source name, not by splitting on
    ' #' / ' Sigma' substrings that only matched one specific file set
  * ffmpeg failures are reported instead of silently producing 0-byte files
  * idempotent — existing mp3s are skipped unless --force
  * works from anywhere (paths are absolute)
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import settings  # noqa: E402

VIDEO_EXT = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}
_ORDINAL = re.compile(r"(?:tutorial|lecture|video|part|episode)?\s*#?\s*(\d{1,3})", re.IGNORECASE)


def lecture_number(filename: str, fallback_index: int) -> str:
    """Pull '1' out of '... Tutorial #1 [fgh].mp4', else fall back to sort order."""
    match = _ORDINAL.search(Path(filename).stem)
    if match:
        return str(int(match.group(1)))
    leading = re.match(r"\s*(\d{1,3})", Path(filename).stem)
    if leading:
        return str(int(leading.group(1)))
    return str(fallback_index)


def lecture_title(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.split(r"\s+Sigma\s+", stem, maxsplit=1, flags=re.IGNORECASE)[0]
    stem = re.sub(r"\[[^\]]*\]", "", stem)
    stem = re.sub(r"\s*\([^)]*(?:official|hd|full)[^)]*\)", "", stem, flags=re.IGNORECASE)
    return " ".join(stem.split()).strip(" -_")


def convert(video_dir: Path, audio_dir: Path, force: bool = False) -> int:
    videos = sorted(p for p in video_dir.iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        print(f"no videos found in {video_dir}")
        return 1
    audio_dir.mkdir(parents=True, exist_ok=True)

    for i, video in enumerate(videos, start=1):
        number = lecture_number(video.name, i)
        title = lecture_title(video.name)
        target = audio_dir / f"{int(number):02d}_{title}.mp3"
        if target.exists() and target.stat().st_size > 0 and not force:
            print(f"skip  {target.name} (exists)")
            continue
        print(f"ffmpeg  {video.name} -> {target.name}")
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-i", str(video),
             "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(target)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print(f"  FAILED: {proc.stderr.strip().splitlines()[-1] if proc.stderr else 'unknown'}")
            continue
        print(f"  ok  {target.stat().st_size / 1e6:.1f} MB")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert lecture videos to 16 kHz mono mp3")
    ap.add_argument("--videos", type=Path, default=settings.videos_dir)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "audios")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    return convert(args.videos, args.out, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
