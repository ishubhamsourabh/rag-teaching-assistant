"""End-to-end smoke test against the real index, embeddings API and LLM.

    python scripts/smoke_test.py            # 6 questions, prints a PASS/FAIL table
    python scripts/smoke_test.py -q "..."   # single question

Exits non-zero if any grounded question fails to retrieve or answer.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import settings  # noqa: E402
from src.index import get_index  # noqa: E402
from src.llm import ServiceError, embeddings_ready  # noqa: E402
from src.pipeline import answer_question  # noqa: E402

QUESTIONS = [
    ("How do I create a form in HTML?", True),
    ("What is the CSS box model?", True),
    ("How do semantic tags differ from divs?", True),
    ("Which lecture covers SEO and core web vitals?", True),
    ("How do I add an image to my page?", True),
    ("How do I make a table in HTML?", True),
    ("Who won the 2018 football World Cup?", False),  # must refuse
    ("Write me a Python quicksort function", False),  # must refuse
    ("How do I cook biryani?", False),  # must refuse
]


def run(question: str, expect_grounded: bool) -> dict:
    t0 = time.perf_counter()
    try:
        result = answer_question(question)
    except ServiceError as exc:
        return {"ok": False, "issue": str(exc), "elapsed": time.perf_counter() - t0}
    elapsed = time.perf_counter() - t0

    grounded = bool(result["grounded"])
    ok = grounded == expect_grounded
    issue = ""
    if not ok:
        issue = f"expected grounded={expect_grounded}, got {grounded}"
    elif not result["answer"].strip():
        ok, issue = False, "empty answer"
    return {"ok": ok, "issue": issue, "elapsed": elapsed, "result": result}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--question", help="run a single question instead of the suite")
    ap.add_argument("-k", "--top-k", type=int, default=None)
    args = ap.parse_args()

    if args.top_k:
        object.__setattr__(settings, "top_k", args.top_k)

    index = get_index()
    print(f"index      {index.size:,} chunks · {len(index.videos())} lectures")
    print(f"embeddings {settings.embed_model} @ {settings.embed_base_url} "
          f"({'ok' if embeddings_ready() else 'DOWN'})")
    print(f"llm        {settings.llm_model} @ {settings.llm_base_url}")
    print(f"top_k={settings.top_k}  min_similarity={settings.min_similarity}\n")

    cases = [(args.question, True)] if args.question else QUESTIONS
    failures = 0
    for question, expect in cases:
        outcome = run(question, expect)
        status = "PASS" if outcome["ok"] else "FAIL"
        if not outcome["ok"]:
            failures += 1
        result = outcome.get("result") or {}
        print(f"[{status}] {question}")
        if result:
            print(f"        grounded={result['grounded']}  reason={result['reason']}  "
                  f"top={result['top_score']}  {outcome['elapsed']:.1f}s  {result['timings']}")
            for ref in result["results"][:3]:
                print(f"        -> V{ref['video']} {ref['start_hms']}-{ref['end_hms']} "
                      f"({ref['score']}) {ref['title'][:46]}")
            answer = result["answer"].replace("\n", " ")
            print(f"        answer: {answer[:260]}")
        if outcome["issue"]:
            print(f"        ISSUE: {outcome['issue']}")
        print()

    total = len(cases)
    print(f"{total - failures}/{total} passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
