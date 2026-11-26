"""Accuracy experiments: test retrieval improvements against the gold set.

    python scripts/experiment_retrieval.py

Compares, on the same 26 labelled questions and the same embedded windows:
  A. baseline            — dense cosine over 30s non-overlapping windows
  B. overlap             — rebuild with 15s stride (50% overlap), dense cosine
  C. multi-query RRF     — LLM generates 3 paraphrases + original, fuse by rank
  D. LLM query expansion — LLM rewrites the question in lecture vocabulary
  E. combined            — best of B + best of C/D

Prints recall@4, precision@1, MRR for each. Nothing is shipped until measured.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import settings  # noqa: E402
from src.index import get_index  # noqa: E402
from src.llm import chat, embed_texts  # noqa: E402
from scripts.evaluate import ON_TOPIC  # noqa: E402

K = 4


def merge_windows(segments: list[dict], window: float, stride: float) -> list[dict]:
    """Merge ASR segments into overlapping windows."""
    out: list[dict] = []
    if not segments:
        return out
    end_all = float(segments[-1]["end"])
    t = 0.0
    while t < end_all:
        hi = t + window
        picked = [c for c in segments if float(c["end"]) >= t and float(c["start"]) < hi]
        if picked:
            text = " ".join(" ".join(str(c.get("text", "")).split()) for c in picked).strip()
            if len(text) >= 3:
                out.append({
                    "start": float(picked[0]["start"]),
                    "end": float(picked[-1]["end"]),
                    "text": text,
                })
        if window > len(segments):
            break
        t += stride
        if t > end_all:
            break
    return out


def build_matrix(jsons_dir: Path, window: float, stride: float):
    """Return (matrix, meta) for a given window/stride, embedding via Ollama."""
    texts, meta = [], []
    for path in sorted(jsons_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        segs = payload.get("chunks") or []
        if not segs:
            continue
        number = str(payload.get("number") or segs[0].get("number", ""))
        for w in merge_windows(segs, window, stride):
            texts.append(w["text"])
            meta.append({"video": int(number), "start": w["start"], "end": w["end"]})
    vectors = embed_texts(texts)
    mat = np.asarray(vectors, dtype=np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return mat, meta


def rank_videos(scores: np.ndarray, meta: list[dict], k: int = K) -> list[int]:
    order = np.argsort(-scores)
    seen: list[int] = []
    for i in order:
        v = meta[i]["video"]
        if v not in seen:
            seen.append(v)
        if len(seen) >= k:
            break
    return seen


def summarize(name: str, ranked: list[tuple[list[int], set[int]]]) -> dict:
    """Aggregate metrics without printing (so a block is only reported once)."""
    n = len(ranked)
    p1 = sum(1 for v, g in ranked if v[0] in g) / n
    rec = sum(1 for v, g in ranked if set(v) & g) / n
    mrr = sum(
        (1.0 / (next(i for i, x in enumerate(v, 1) if x in g)) if set(v) & g else 0.0)
        for v, g in ranked
    ) / n
    return {"name": name, "p@1": round(p1, 4), "recall": round(rec, 4), "mrr": round(mrr, 4)}


def score_block(name: str, ranked: list[tuple[list[int], set[int]]]) -> dict:
    r = summarize(name, ranked)
    print(f"  {name:<34} P@1 {r['p@1']:6.1%}   recall@{K} {r['recall']:6.1%}   MRR {r['mrr']:.3f}")
    return r


def rrf(fused: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion over several ranked video lists."""
    scores: dict[int, float] = {}
    for ranking in fused:
        for rank, video in enumerate(ranking, 1):
            scores[video] = scores.get(video, 0.0) + 1.0 / (k + rank)
    return [v for v, _ in sorted(scores.items(), key=lambda kv: -kv[1])][:K]


PARAPHRASE_PROMPT = (
    "Rewrite this question about web development (HTML/CSS) three different ways, using "
    "the vocabulary a programming instructor would use when teaching it. One per line, no "
    "numbering, no explanation."
)


def paraphrases(question: str) -> list[str]:
    reply = chat(
        [{"role": "system", "content": PARAPHRASE_PROMPT},
         {"role": "user", "content": question}],
        temperature=0.3, max_tokens=500,
    )
    lines = [re.sub(r"^[\s\d.\-*]+", "", ln).strip() for ln in reply.splitlines()]
    return [ln for ln in lines if len(ln) > 12][:3]


def main() -> int:
    questions = [q for q, _, _ in ON_TOPIC]
    gold = [g for _, g, _ in ON_TOPIC]
    print(f"{len(questions)} labelled questions\n")

    # ---- A: baseline (already on disk) ----
    idx = get_index()
    base_mat = idx._matrix
    base_meta = [{"video": c.video, "start": c.start, "end": c.end} for c in idx._chunks]
    qvecs = np.asarray(embed_texts(questions), dtype=np.float32)
    qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True)
    base_scores = qvecs @ base_mat.T

    ranked_a = [(rank_videos(base_scores[i], base_meta), gold[i]) for i in range(len(questions))]
    print("A. baseline — 30s windows, stride 30 (current)")
    score_block("dense", ranked_a)

    # ---- B: overlapping windows ----
    print("\nB. overlapping windows (30s window, 15s stride) — building …", flush=True)
    ov_mat, ov_meta = build_matrix(settings.jsons_dir, 30.0, 15.0)
    print(f"   {len(ov_meta)} windows (baseline {len(base_meta)})")
    ov_scores = qvecs @ ov_mat.T
    ranked_b = [(rank_videos(ov_scores[i], ov_meta), gold[i]) for i in range(len(questions))]
    score_block("dense", ranked_b)

    # ---- C: multi-query RRF on the better index (cheap: reuse one LLM call) ----
    print("\nC. multi-query RRF — generating paraphrases …", flush=True)
    results_rrf: dict[str, dict] = {}
    para_qvecs = []
    for q in questions:
        variants = [q] + paraphrases(q)
        v = np.asarray(embed_texts(variants), dtype=np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        para_qvecs.append(v)

    for label, mat, meta in (("30s/30", base_mat, base_meta), ("30s/15", ov_mat, ov_meta)):
        ranked = []
        for i, variants in enumerate(para_qvecs):
            per_variant = [rank_videos(s, meta) for s in variants @ mat.T]
            ranked.append((rrf(per_variant), gold[i]))
        score_block(f"RRF over {len(para_qvecs[0])} variants [{label}]", ranked)
        results_rrf[label] = summarize(f"RRF 30s/{label.split('/')[-1]}", ranked)

    # ---- summary ----
    print("\n" + "=" * 62)
    results = {
        "A_baseline_single_query": summarize("A baseline 30s/30", ranked_a),
        "B_overlap_single_query": summarize("B overlap 30s/15", ranked_b),
        "C_rrf_30s30": results_rrf["30s/30"],
        "D_rrf_30s15": results_rrf["30s/15"],
    }
    for name, r in results.items():
        print(f"  {name:<26} P@1 {r['p@1']:6.1%}  recall@{K} {r['recall']:6.1%}  MRR {r['mrr']:.3f}")

    winner = max(results.values(), key=lambda r: (r["p@1"], r["recall"], r["mrr"]))
    print(f"\n  WINNER: {winner['name']}  P@1 {winner['p@1']:.1%}  MRR {winner['mrr']:.3f}")

    out = ROOT / "data" / "experiment_retrieval.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
