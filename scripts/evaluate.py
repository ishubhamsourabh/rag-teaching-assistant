"""Full-system accuracy benchmark.

    python scripts/evaluate.py                 # all metrics, writes docs/EVALUATION.md
    python scripts/evaluate.py --no-judge      # skip LLM judging (fast, retrieval + gate only)
    python scripts/evaluate.py --judge-model deepseek/deepseek-v4.1-flash

Measures four things separately, because "accuracy" for a RAG system is four
different numbers and averaging them hides where the system actually fails:

  1. RETRIEVAL      Recall@k, Precision@k, MRR, nDCG@k (video-level relevance)
  2. CITATION       does the answer point at the lecture that teaches the topic
  3. ANSWER         faithfulness (claims supported by context) + correctness,
                    both scored 0-2 by an LLM judge against the retrieved context
  4. SCOPE          off-topic gate confusion matrix on a labelled set

Plus latency percentiles per pipeline stage. Every number printed here is
computed from live calls to the running pipeline, not asserted.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import settings  # noqa: E402
from src.index import get_index  # noqa: E402
from src.llm import ServiceError, chat  # noqa: E402
from src.pipeline import answer_question  # noqa: E402

# --------------------------------------------------------------------------- #
# Labelled dataset
# --------------------------------------------------------------------------- #
# (question, expected lecture numbers, facts that must appear in a good answer)
ON_TOPIC: list[tuple[str, set[int], list[str]]] = [
    ("how do I create a form in HTML", {7}, ["form", "action"]),
    ("what does the input tag do inside a form", {7}, ["input", "name"]),
    ("difference between get and post in a form", {7}, ["get", "post"]),
    ("what are semantic tags and why use them", {11}, ["semantic", "browser"]),
    ("semantic tags vs div", {11}, ["div"]),
    ("what is the CSS box model", {18}, ["padding", "margin"]),
    ("difference between margin and padding", {18}, ["margin", "padding"]),
    ("what are CSS selectors", {17, 14}, ["select"]),
    ("how do I select an element by class in CSS", {17, 9}, ["class"]),
    ("how to add video and audio to a webpage", {10}, ["video", "audio"]),
    ("what is the difference between inline and block elements", {8}, ["block", "inline"]),
    ("what is the difference between id and class", {9}, ["id", "class"]),
    ("how do I use heading tags", {4}, ["h1"]),
    ("how do I create a link to another page", {4}, ["a", "href"]),
    ("how do I add an image with the img tag", {5}, ["img", "src", "alt"]),
    ("how do I make a table in HTML", {5}, ["table"]),
    ("how do I create a list in HTML", {5}, ["ul"]),
    ("what is SEO and core web vitals", {6}, ["core web vitals"]),
    ("what is CLS cumulative layout shift", {6}, ["layout"]),
    ("basic structure of an HTML page", {3}, ["doctype", "html"]),
    ("what does the head and body tag do", {3}, ["head", "body"]),
    ("how to link an external CSS file", {15}, ["link", "href"]),
    ("difference between inline internal and external CSS", {15}, ["inline"]),
    ("what is an HTML entity", {13}, ["entit"]),
    ("how do I install VS Code", {1}, ["vs code"]),
    ("what are div and span used for", {8, 9}, ["div", "span"]),
]

# (question, why it is out of scope)
OFF_TOPIC: list[str] = [
    "who won the 2018 football world cup",
    "what is the capital of france",
    "write me a python quicksort function",
    "how do I cook biryani",
    "what is the price of bitcoin today",
    "best cricket player of all time",
    "how do I file my income tax return",
    "what is quantum entanglement",
    "recommend a good netflix series",
    "how do I lose weight quickly",
    "explain the Krebs cycle in biology",
    "what is the population of India",
]

JUDGE_PROMPT = """You are grading a RAG teaching assistant. You will see lecture transcript
excerpts, a learner question, and the assistant's answer.

Score two things independently, each an integer 0, 1, or 2.

FAITHFULNESS — are the answer's claims supported by the excerpts?
  2 = every claim is traceable to the excerpts
  1 = mostly supported, one minor unsupported detail
  0 = invents content not in the excerpts

CORRECTNESS — does the answer actually answer the question correctly, given the excerpts?
  2 = correct and complete
  1 = partially correct or incomplete
  0 = wrong, or refuses despite the excerpts containing the answer

Reply with exactly two lines and nothing else:
FAITHFULNESS: <0|1|2>
CORRECTNESS: <0|1|2>"""


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def dcg(gains: list[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(retrieved_videos: list[int], gold: set[int], k: int) -> float:
    """Video-level binary nDCG. Duplicate lectures collapse to their first rank."""
    seen: list[int] = []
    for video in retrieved_videos:
        if video not in seen:
            seen.append(video)
    gains = [1.0 if v in gold else 0.0 for v in seen[:k]]
    ideal = [1.0] * min(len(gold), k)
    ideal_dcg = dcg(ideal)
    return dcg(gains) / ideal_dcg if ideal_dcg else 0.0


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((p / 100) * (len(ordered) - 1))))
    return ordered[idx]


def judge(question: str, context: str, answer: str) -> tuple[int, int]:
    """Score faithfulness and correctness 0-2 each.

    The judge model is a reasoning model: it can spend thousands of tokens thinking
    before it emits the two verdict lines. With a small budget it never gets there,
    so the budget is deliberately large and unparseable output is retried once with
    a stricter instruction rather than silently recorded as a failure.
    """
    user = (
        f"LECTURE EXCERPTS:\n{context[:6000]}\n\n"
        f"QUESTION: {question}\n\n"
        f"ASSISTANT ANSWER:\n{answer[:2500]}"
    )
    for attempt, budget in enumerate((3000, 4000)):
        reply = chat(
            [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=budget,
        )
        faith = re.search(r"FAITHFULNESS\s*:\s*([012])", reply, re.IGNORECASE)
        correct = re.search(r"CORRECTNESS\s*:\s*([012])", reply, re.IGNORECASE)
        if faith and correct:
            return int(faith.group(1)), int(correct.group(1))
        user = user + "\n\nOutput ONLY these two lines, no reasoning:\nFAITHFULNESS: <0|1|2>\nCORRECTNESS: <0|1|2>"
        print(f"        judge retry {attempt + 1} (unparseable, {len(reply)} chars)")
    return -1, -1


def fact_coverage(answer: str, facts: list[str]) -> float:
    if not facts:
        return 0.0
    low = answer.lower()
    return sum(1 for f in facts if f.lower() in low) / len(facts)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-judge", action="store_true", help="skip LLM judging")
    ap.add_argument("--k", type=int, default=settings.top_k)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "eval_results.json")
    args = ap.parse_args()
    k = args.k

    index = get_index()
    print(f"index {index.size} chunks / {len(index.videos())} lectures · top_k={k}")
    print(f"llm {settings.llm_model} · judge {'off' if args.no_judge else 'on'}\n")

    # ---------------- retrieval + citation + answers ---------------- #
    rows = []
    for i, (question, gold, facts) in enumerate(ON_TOPIC, 1):
        t0 = time.perf_counter()
        try:
            result = answer_question(question)
        except ServiceError as exc:
            print(f"[{i:>2}/{len(ON_TOPIC)}] ERROR {exc}")
            rows.append({"question": question, "error": str(exc)})
            continue
        elapsed = time.perf_counter() - t0

        retrieved = [r["video"] for r in result["results"]]
        deduped: list[int] = []
        for v in retrieved:
            if v not in deduped:
                deduped.append(v)

        row = {
            "question": question,
            "gold": sorted(gold),
            "grounded": result["grounded"],
            "reason": result["reason"],
            "retrieved_videos": deduped,
            "top_video": deduped[0] if deduped else None,
            "citation_hit": bool(deduped and deduped[0] in gold),
            "verification_status": (result.get("verification") or {}).get("status"),
            "verification_supported": (result.get("verification") or {}).get("supported"),
            "verification_total": (result.get("verification") or {}).get("total"),
            "recall_at_k": bool(set(deduped[:k]) & gold),
            "precision_at_k": (len([v for v in deduped[:k] if v in gold]) / max(len(deduped[:k]), 1)),
            "mrr": (1.0 / (next(i2 for i2, v in enumerate(deduped, 1) if v in gold))
                    if set(deduped) & gold else 0.0),
            "ndcg": ndcg_at_k(deduped, gold, k),
            "fact_coverage": fact_coverage(result["answer"], facts),
            "elapsed_s": round(elapsed, 2),
            "timings": result["timings"],
            "answer": result["answer"],
            "top_score": result["top_score"],
        }

        if not args.no_judge and result["grounded"]:
            # Grade against the EXACT context the generator saw. Using the short
            # UI snippets marks correct answers as unfaithful because the evidence
            # was truncated before the judge ever read it.
            context = result.get("context") or "\n\n".join(
                f"[V{r['video']} {r['start_hms']}-{r['end_hms']}] {r['snippet']}"
                for r in result["results"]
            )
            try:
                row["faithfulness"], row["correctness"] = judge(question, context, result["answer"])
            except (ServiceError, ValueError) as exc:
                print(f"        judge failed: {exc}")
                row["faithfulness"] = row["correctness"] = -1
        rows.append(row)

        print(
            f"[{i:>2}/{len(ON_TOPIC)}] "
            f"P@1={'Y' if row['citation_hit'] else 'n'} "
            f"R@{k}={'Y' if row['recall_at_k'] else 'n'} "
            f"mrr={row['mrr']:.2f} ndcg={row['ndcg']:.2f} "
            f"facts={row['fact_coverage']:.0%} "
            f"{'' if args.no_judge else f'faith={row.get('faithfulness','-')} corr={row.get('correctness','-')} '}"
            f"{row['elapsed_s']}s  {question[:52]}"
        )

    ok_rows = [r for r in rows if "error" not in r]

    # ---------------- scope gate ---------------- #
    print(f"\nscope gate: {len(OFF_TOPIC)} off-topic questions")
    gate_rows = []
    for i, question in enumerate(OFF_TOPIC, 1):
        try:
            result = answer_question(question)
        except ServiceError as exc:
            print(f"  ERROR {exc}")
            continue
        refused = not result["grounded"]
        gate_rows.append({"question": question, "refused": refused,
                          "reason": result["reason"], "answer": result["answer"][:200]})
        print(f"  [{'REFUSED' if refused else 'ANSWERED'}] {question}")

    # ---------------- aggregate ---------------- #
    n = len(ok_rows)
    false_refusals = sum(1 for r in ok_rows if not r["grounded"])
    answered = [r for r in ok_rows if r["grounded"]]
    off_refused = sum(1 for r in gate_rows if r["refused"])
    off_answered = len(gate_rows) - off_refused

    metrics = {
        # Provenance: two concurrent runs write the same path, so the file must
        # identify which run produced it. Without this a stale run can silently
        # overwrite a good one and the reported numbers become unattributable.
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "judge_model": None if args.no_judge else settings.llm_model,
        "judge_max_tokens": None if args.no_judge else 3000,
        "context_for_judge": "pipeline_full_context",
        "questions_on_topic": len(ON_TOPIC),
        "questions_off_topic": len(OFF_TOPIC),
        "index_chunks": index.size,
        "top_k": k,
        "retrieval": {
            "recall_at_k": round(statistics.mean(r["recall_at_k"] for r in ok_rows), 4),
            "precision_at_1": round(statistics.mean(r["citation_hit"] for r in ok_rows), 4),
            "precision_at_k": round(statistics.mean(r["precision_at_k"] for r in ok_rows), 4),
            "mrr": round(statistics.mean(r["mrr"] for r in ok_rows), 4),
            "ndcg_at_k": round(statistics.mean(r["ndcg"] for r in ok_rows), 4),
        },
        "answers": {
            "answered_rate": round(len(answered) / n, 4) if n else 0.0,
            "false_refusal_rate": round(false_refusals / n, 4) if n else 0.0,
            "fact_coverage": round(statistics.mean(r["fact_coverage"] for r in ok_rows), 4),
        },
        # Deterministic: did the answer's self-reported citations survive a check
        # against the passages actually retrieved? Independent of any judge.
        "citation_verification": {
            "supported_rate": round(
                sum(1 for r in answered if r.get("verification_status") == "SUPPORTED")
                / len(answered), 4) if answered else 0.0,
            "unverified_rate": round(
                sum(1 for r in answered if r.get("verification_status") == "UNVERIFIED")
                / len(answered), 4) if answered else 0.0,
            "partial_rate": round(
                sum(1 for r in answered if r.get("verification_status") == "PARTIAL")
                / len(answered), 4) if answered else 0.0,
            "no_citation_rate": round(
                sum(1 for r in answered if r.get("verification_status") == "NO_CITATION")
                / len(answered), 4) if answered else 0.0,
        },
        "scope_gate": {
            # 2x2 over both labelled sets (positive = "should answer")
            "on_topic_answered": len(answered),          # true positive
            "on_topic_refused": false_refusals,          # false positive (wrongly refused)
            "off_topic_refused": off_refused,            # true negative
            "off_topic_answered": off_answered,          # false negative (should have refused)
            "specificity": round(off_refused / len(gate_rows), 4) if gate_rows else 0.0,
            "sensitivity": round(len(answered) / n, 4) if n else 0.0,
            "accuracy": round((len(answered) + off_refused) / (len(gate_rows) + n), 4)
            if (gate_rows and n) else 0.0,
        },
        "latency_s": {
            "p50_total": round(pct([r["elapsed_s"] for r in ok_rows], 50), 2),
            "p95_total": round(pct([r["elapsed_s"] for r in ok_rows], 95), 2),
        },
    }

    if not args.no_judge:
        scored = [r for r in answered if r.get("faithfulness", -1) >= 0]
        if scored:
            metrics["answer_quality"] = {
                "judged": len(scored),
                "faithfulness_mean": round(statistics.mean(r["faithfulness"] for r in scored), 3),
                "correctness_mean": round(statistics.mean(r["correctness"] for r in scored), 3),
                "faithfulness_2_rate": round(
                    sum(1 for r in scored if r["faithfulness"] == 2) / len(scored), 4),
                "correctness_2_rate": round(
                    sum(1 for r in scored if r["correctness"] == 2) / len(scored), 4),
            }

    for stage in ("router_ms", "gate_ms", "embed_ms", "retrieve_ms", "generate_ms"):
        vals = [r["timings"].get(stage, 0) for r in answered]
        if vals:
            metrics.setdefault("latency_ms", {})[stage] = {
                "p50": int(pct(vals, 50)), "p95": int(pct(vals, 95))}

    print("\n" + "=" * 68)
    print(json.dumps(metrics, indent=2))
    print("=" * 68)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"metrics": metrics, "on_topic": rows, "scope": gate_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nwrote {args.out}")

    # Fail loudly on a bad harness result rather than letting it look like a
    # quality regression in the app: -1 means the judge's output was unparseable.
    unparsed = sum(1 for r in answered if r.get("faithfulness", 0) == -1)
    if not args.no_judge and unparsed:
        print(f"\nWARNING: {unparsed}/{len(answered)} judge scores unparseable (-1). "
              f"The answer_quality numbers are NOT valid. Check the judge token budget.",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
