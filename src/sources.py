"""Lecture video sources: local file, or YouTube embed.

Why this exists: a demo needs playable video, but the lectures are CodeWithHarry's
copyrighted YouTube content and the full 18 total ~4 hours / several GB. Downloading
them into the repo would be a copyright problem and would blow past every serverless
size limit. So the player has two modes:

  local    the mp4 exists in data/videos/ -> streamed by Flask (dev, full control)
  youtube  no local file -> embed the original public YouTube video at the right
           second via iframe, using youtube-nocookie.com

Both modes jump to the cited timestamp, so the demo behaves identically to a user.
The video id -> lecture number mapping is a static table because the playlist order
is fixed; scripts/fetch_videos.py regenerates the ids if the playlist changes.
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import settings

# Lecture number -> YouTube id, in Sigma Web Development Course playlist order
# (PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w). Verified against the transcripts: titles and
# durations match to within a second, so timestamp offsets line up.
YOUTUBE_IDS: dict[int, str] = {
    1: "tVzUXW6siu0",   # Installing VS Code & How Websites Work
    2: "kJEsTjH5mVg",   # Your First HTML Website
    3: "BGeDBfCIqas",   # Basic Structure of an HTML Website
    4: "nXba2-mgn1k",   # Heading, Paragraphs and Links
    5: "1BsVhumGlNc",   # Image, Lists, and Tables in HTML
    6: "CyRlWlaJnTY",   # SEO and Core Web Vitals in HTML
    7: "tLBlhp0SA_0",   # Forms and input tags in HTML
    8: "vnnlUCLfn6I",   # Inline & Block Elements in HTML
    9: "vlAWzsGd-Yk",   # Id & Classes in HTML
    10: "XZwBNDGuWGU",  # Video, Audio & Media in HTML
    11: "fhoDRB53DwY",  # Semantic Tags in HTML
    12: "5xFRg_TzlAg",  # Exercise 1 - Pure HTML Media Player
    13: "cvsbHZcDx8w",  # Entities, Code tag and more on HTML
    14: "1dkfuga2_Ps",  # Introduction to CSS
    15: "-XwZpYIyCEA",  # Inline, Internal & External CSS
    16: "anGMeDGvZhw",  # Exercise 1 - Solution & Shoutouts
    17: "1cEG1T8beO4",  # CSS Selectors MasterClass
    18: "Xrxd6cEajhM",  # CSS Box Model - Margin, Padding & Borders
}

MANIFEST = settings.videos_dir / "manifest.json"


def _local_file(video: int) -> Path:
    return settings.videos_dir / f"{video}.mp4"


def local_manifest() -> dict[int, dict]:
    """Optional manifest written by scripts/fetch_videos.py (id, title, duration)."""
    if not MANIFEST.exists():
        return {}
    try:
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[int, dict] = {}
    for key, value in data.items():
        try:
            out[int(key)] = value
        except (TypeError, ValueError):
            continue
    return out


def source_for(video: int, start_seconds: float = 0) -> dict:
    """Resolve the best playable source for a lecture.

    Returns a dict the frontend can act on without a second request:
        mode        "local" | "youtube" | "unavailable"
        src         URL to feed the <video> element (local mode only)
        embed_url   iframe URL cued to the timestamp (youtube mode only)
        start       integer seconds to seek to
    """
    start = max(0, int(start_seconds))
    if _local_file(video).exists():
        return {
            "mode": "local",
            "src": f"/video/{video}.mp4",
            "embed_url": None,
            "start": start,
            "label": "local file, in-repo",
        }

    yt_id = YOUTUBE_IDS.get(video)
    if yt_id:
        # youtube-nocookie avoids ad-tracking cookies; start= cues the timestamp.
        # rel=0 keeps the end-screen to the same channel, modestly.
        return {
            "mode": "youtube",
            "src": None,
            "embed_url": (
                f"https://www.youtube-nocookie.com/embed/{yt_id}"
                f"?start={start}&autoplay=1&rel=0&modestbranding=1"
            ),
            "watch_url": f"https://www.youtube.com/watch?v={yt_id}&t={start}s",
            "start": start,
            "label": f"YouTube · CodeWithHarry · lecture {video}",
        }

    return {
        "mode": "unavailable",
        "src": None,
        "embed_url": None,
        "start": start,
        "label": "no video source for this lecture",
    }


def catalogue() -> dict[int, dict]:
    """Per-lecture source summary for the sidebar (mode + ids, no URLs)."""
    return {
        video: {"youtube_id": YOUTUBE_IDS.get(video), "local": _local_file(video).exists()}
        for video in YOUTUBE_IDS
    }
