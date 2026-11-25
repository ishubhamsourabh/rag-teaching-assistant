"""Retrieval quality check: does the right lecture come back for a question?

    python scripts/eval_retrieval.py

Prints recall@k and MRR over a hand-labelled set of questions with the lecture
that actually teaches the answer. Use it after changing the chunk window or the
embedding model — numbers, not vibes.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.config import settings  # noqa: E402
from src.index import get_index  # noqa: E402
from src.llm import embed_texts  # noqa: E402

# question -> lecture number that actually teaches it
GOLD: dict[str, int] = {
    "how do i create a form in html": 7,
    "what is the input tag": 7,
    "what are semantic tags": 11,
    "css box model margin padding": 18,
    "what are css selectors": 17,
    "how to add video and audio": 10,
    "inline vs block elements": 8,
    "what is id and class": 9,
    "heading paragraph and links": 4,
    "seo core web vitals": 6,
    "how to make a table in html": 5,
    "how to use the img tag": 5,
    "how to link external css": 15,
    "basic structure of an html website": 3,
    "how to install vs code": 1,
    "what does a doctype do": 3,
}

OFF_TOPIC = [
    "who won the 2018 football world cup",
    "what is the capital of france",
    "write me a python quicksort function",
    "how do i cook biryani",
    "what is the price of bitcoin today",
    "best cricket player of all time",
    "how do i file my income tax return",
    "what is quantum entanglement",
    "recommend a good netflix series",
    "how do i lose weight quickly",
]


def main() -> int:
    index = get_index()
    k = settings.top_k
    print(f"index: {index.size} chunks · {len(index.videos())} lectures · top_k={k}\n")

    vectors = embed_texts(list(GOLD))
    hits_at = {1: 0, k: 0}
    reciprocal = 0.0
    per_video_hits = 0

    for (question, expected), vector in zip(GOLD.items(), vectors):
        results = index.search(vector, max(k, 5))
        videos = [chunk.video for chunk, _ in results]
        rank = videos.index(expected) + 1 if expected in videos else None
        per_video_hits += expected in videos
        if rank == 1:
            hits_at[1] += 1
        if rank and rank <= k:
            hits_at[k] += 1
        if rank:
            reciprocal += 1 / rank
        mark = "OK " if rank else "MISS"
        got = ",".join(f"V{v}" for v in videos[:4])
        print(f"  [{mark}] V{expected:<3} got {got:<20} rank={rank}  {question}")

    total = len(GOLD)
    print(f"\n  precision@1  {hits_at[1]}/{total} = {hits_at[1] / total:.1%}")
    print(f"  recall@{k}     {hits_at[k]}/{total} = {hits_at[k] / total:.1%}")
    print(f"  MRR          {reciprocal / total:.3f}")
    print(f"  any-video-in-top{k}: {per_video_hits}/{total}")

    off_vectors = embed_texts(OFF_TOPIC)
    top_scores = [index.search(v, 1)[0][1] for v in off_vectors]
    on_top_scores = [index.search(v, 1)[0][1] for v in vectors]
    print(f"\n  on-topic top-1 score : min {min(on_top_scores):.3f}  mean {np.mean(on_top_scores):.3f}")
    print(f"  off-topic top-1 score: max {max(top_scores):.3f}  mean {np.mean(top_scores):.3f}")
    print(f"  MIN_SIMILARITY is {settings.min_similarity} — off-topic max must sit below it "
          f"for the similarity floor to work alone (it typically does not; the LLM gate covers this)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
