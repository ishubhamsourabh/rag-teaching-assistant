"""Download the lecture videos for a working demo.

    python scripts/fetch_videos.py                 # all 18 (448 MB)
    python scripts/fetch_videos.py --limit 3       # first 3, enough for a demo

Writes data/videos/<n>.mp4 plus data/videos/manifest.json (id, title, duration).
Durations are checked against the transcript index so a mismatched download is caught
before it produces wrong timestamps.

The lectures are CodeWithHarry's copyrighted YouTube content. They are fetched for local
demo use and are gitignored: this script, not the files, is what ships.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.sources import YOUTUBE_IDS  # noqa: E402


def download(video: int, yt_id: str, out_dir: Path, height: int) -> dict | None:
    target = out_dir / f"{video}.mp4"
    if target.exists() and target.stat().st_size > 100_000:
        print(f"  skip {video} (exists, {target.stat().st_size / 1e6:.0f} MB)")
    else:
        cmd = [
            sys.executable, "-m", "yt_dlp",
            "-f", f"bv*[height<={height}][ext=mp4]+ba[ext=m4a]/b[height<={height}][ext=mp4]/b",
            "--merge-output-format", "mp4",
            "-o", str(out_dir / f"{video}.%(ext)s"),
            f"https://www.youtube.com/watch?v={yt_id}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not target.exists():
            print(f"  FAILED {video}: {proc.stderr.strip().splitlines()[-1:] or 'unknown'}")
            return None
        print(f"  ok   {video} -> {target.stat().st_size / 1e6:.0f} MB")

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(target)],
        capture_output=True, text=True,
    )
    try:
        duration = round(float(probe.stdout.strip()), 1)
    except ValueError:
        duration = None
    return {"youtube_id": yt_id, "file": target.name, "duration_s": duration}


def main() -> int:
    ap = argparse.ArgumentParser(description="Download lecture videos from YouTube")
    ap.add_argument("--limit", type=int, default=0, help="only the first N lectures")
    ap.add_argument("--height", type=int, default=480, help="max video height (480 keeps it small)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "videos")
    args = ap.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = sorted(YOUTUBE_IDS)[: args.limit] if args.limit else sorted(YOUTUBE_IDS)
    print(f"fetching {len(wanted)} lectures into {out_dir} (max {args.height}p)\n")

    manifest: dict[str, dict] = {}
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}

    # Expected durations from the transcript index, to catch a wrong video.
    expected: dict[int, float] = {}
    try:
        from src.index import get_index

        for video, group in get_index()._by_video.items():
            expected[video] = round(group[-1].end, 0)
    except Exception:  # noqa: BLE001 - index optional for this check
        pass

    failures = 0
    for video in wanted:
        entry = download(video, YOUTUBE_IDS[video], out_dir, args.height)
        if entry is None:
            failures += 1
            continue
        if video in expected and entry["duration_s"]:
            delta = entry["duration_s"] - expected[video]
            entry["expected_duration_s"] = expected[video]
            # Direction matters. The transcript ending slightly BEFORE the file means
            # trailing outro music or silence Whisper did not transcribe — harmless,
            # because every cited timestamp is inside the transcribed range. The file
            # ending before the transcript would mean missing content, which is broken.
            entry["duration_matches_index"] = abs(delta) <= 5
            if delta > 5:
                print(f"       note: file is {delta:.0f}s longer than the transcript "
                      f"({expected[video]}s) — trailing outro/silence, timestamps unaffected")
            elif delta < -5:
                print(f"       WARNING file is {abs(delta):.0f}s SHORTER than the transcript "
                      f"({expected[video]}s) — transcribe and video may not match")
        manifest[str(video)] = entry

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total = sum((out_dir / e["file"]).stat().st_size for e in manifest.values()
                if (out_dir / e["file"]).exists()) / 1e9
    print(f"\n{len(manifest)} lectures, {total:.2f} GB, failures: {failures} -> {manifest_path}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
