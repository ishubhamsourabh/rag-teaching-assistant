"""Retrieval pipeline: question -> gate -> vector -> hits -> answer + citations."""
from __future__ import annotations

import time

from . import rag, verify
from .config import settings
from .index import get_index
from .llm import ServiceError, embed_query


def answer_question(question: str, history: list[dict] | None = None) -> dict:
    """Run the full RAG turn.

    Returns a dict shaped for the API:
        answer      str   grounded answer (or a refusal)
        results     list  per-chunk citations with video + timestamps
        verification dict citation audit: SUPPORTED / PARTIAL / UNVERIFIED / NO_CITATION
        grounded    bool  False when the question was rejected or nothing matched
        reason      str   why a turn was not grounded ("off_topic" | "no_match")
        timings     dict  gate / embed / retrieve / generate milliseconds
        top_score   float best cosine similarity seen
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("question must be a non-empty string")

    index = get_index()
    timings: dict[str, int] = {}

    def reject(reason: str, top_score: float = 0.0) -> dict:
        for key in ("embed_ms", "retrieve_ms"):
            timings.setdefault(key, 0)
        timings["generate_ms"] = 0
        return {
            "answer": rag.refusal(),
            "results": [],
            "grounded": False,
            "reason": reason,
            "top_score": round(top_score, 4),
            "timings": timings,
            "query": question,
        }

    # 1. Scope check. Vector scores alone cannot tell "how do I write a table"
    #    from "write me a quicksort"; a one-word classifier can.
    t0 = time.perf_counter()
    on_topic = rag.is_on_topic(question)
    timings["gate_ms"] = int((time.perf_counter() - t0) * 1000)
    if not on_topic:
        return reject("off_topic")

    # 2. Embed + retrieve.
    t1 = time.perf_counter()
    query_vector = embed_query(question)
    timings["embed_ms"] = int((time.perf_counter() - t1) * 1000)

    t2 = time.perf_counter()
    hits = index.search(query_vector, settings.top_k)
    timings["retrieve_ms"] = int((time.perf_counter() - t2) * 1000)

    top_score = hits[0][1] if hits else 0.0
    relevant = [(c, s) for c, s in hits if s >= settings.min_similarity]
    if not relevant:
        return reject("no_match", top_score)

    # 3. Rebuild contiguous windows so the model sees explanations, not clauses.
    context_chunks = index.expand(relevant)
    context_text = rag.build_context(context_chunks)

    t3 = time.perf_counter()
    answer = rag.generate_answer(question, context_chunks, history)
    timings["generate_ms"] = int((time.perf_counter() - t3) * 1000)

    results = []
    for chunk, score in relevant:
        ref = chunk.as_ref()
        ref["score"] = round(score, 4)
        ref["snippet"] = chunk.text[:320] + ("…" if len(chunk.text) > 320 else "")
        results.append(ref)

    return {
        "answer": answer.strip(),
        "results": results,
        "context": context_text,
        "verification": verify.verify(answer, context_chunks),
        "grounded": True,
        "reason": "ok",
        "top_score": round(top_score, 4),
        "timings": timings,
        "query": question,
    }


__all__ = ["answer_question", "ServiceError"]
