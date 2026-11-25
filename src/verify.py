"""Citation verification.

The failure this fixes, measured in docs/EVALUATION.md: an answer can be *correct* while
citing the *wrong lecture*. "How do I use heading tags" answers well but points at the
semantic-tags lecture, so a learner who clicks the timestamp lands somewhere useless.

So we do not trust the citation the model writes. We parse every "(Video 7, 4:12-5:30)"
out of the answer, then check it against two independent sources of truth:

  SUPPORTED     the cited window is one we actually retrieved  -> trustworthy
  UNVERIFIED    the cited window was never retrieved           -> model inferred it
  NO_CITATION   the answer makes claims but cites nothing      -> learner gets no pointer

This is a grounding check, not a correctness check. It cannot tell you the answer is
right; it tells you whether you can *go and check* the answer at the timestamp given.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .index import Chunk, hms

# "(Video 7, 4:12–5:30)", "Video 7 at 4:12", "video 7, 1:50" — tolerate the shapes
# the model actually emits rather than demanding one canonical form.
_CITE = re.compile(
    r"video\s*(\d{1,3})"                      # video number
    r"(?:\s*[,:\-–—]?\s*)"                    # separator
    r"(?:at\s+)?"
    r"(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[–\-—]\s*\d{1,2}:\d{2}(?::\d{2})?)?)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Citation:
    video: int
    start_s: float | None
    end_s: float | None
    raw: str

    def as_dict(self) -> dict:
        return {
            "video": self.video,
            "start": None if self.start_s is None else int(self.start_s),
            "end": None if self.end_s is None else int(self.end_s),
            "label": self.raw.strip(),
        }


def parse_seconds(stamp: str) -> float | None:
    parts = stamp.strip().split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    return None


def extract_citations(answer: str) -> list[Citation]:
    found: list[Citation] = []
    for match in _CITE.finditer(answer):
        video = int(match.group(1))
        span = match.group(2)
        start = end = None
        if span:
            halves = re.split(r"[–\-—]", span, maxsplit=1)
            start = parse_seconds(halves[0])
            end = parse_seconds(halves[1]) if len(halves) > 1 else None
        found.append(Citation(video=video, start_s=start, end_s=end, raw=match.group(0)))
    return found


def verify(answer: str, retrieved: list[Chunk], tolerance_s: float = 45.0) -> dict:
    """Cross-check the answer's citations against the passages actually retrieved.

    tolerance_s exists because the model rounds timestamps when it quotes them; a
    citation 20s off a retrieved window is still honest, one pointing at a lecture we
    never retrieved is not.
    """
    citations = extract_citations(answer)
    retrieved_videos = {c.video for c in retrieved}

    checked: list[dict] = []
    for cite in citations:
        entry = cite.as_dict()
        if cite.video not in retrieved_videos:
            entry["status"] = "UNVERIFIED"
            entry["detail"] = f"lecture {cite.video} was not among the retrieved passages"
            checked.append(entry)
            continue

        if cite.start_s is None:
            entry["status"] = "SUPPORTED"
            entry["detail"] = "lecture retrieved; no timestamp to check"
            checked.append(entry)
            continue

        same_video = [c for c in retrieved if c.video == cite.video]
        best = min(
            same_video,
            key=lambda c: abs(c.start - cite.start_s) if cite.start_s is not None else 0.0,
        )
        delta = abs(best.start - cite.start_s)
        if delta <= tolerance_s:
            entry["status"] = "SUPPORTED"
            entry["detail"] = f"matches retrieved window at {hms(best.start)} (off by {int(delta)}s)"
            entry["matched_window"] = {"start": int(best.start), "end": int(best.end)}
        else:
            entry["status"] = "UNVERIFIED"
            entry["detail"] = (
                f"nearest retrieved window in lecture {cite.video} is {hms(best.start)} "
                f"({int(delta)}s away)"
            )
        checked.append(entry)

    supported = sum(1 for c in checked if c["status"] == "SUPPORTED")
    if not checked:
        status = "NO_CITATION"
    elif supported == len(checked):
        status = "SUPPORTED"
    elif supported:
        status = "PARTIAL"
    else:
        status = "UNVERIFIED"

    return {
        "status": status,
        "supported": supported,
        "total": len(checked),
        "citations": checked,
    }
