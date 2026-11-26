"""Retrieval pipeline: question -> route/expand -> multi-query retrieve -> answer -> verify."""
from __future__ import annotations

import time

from . import rag, verify
from .config import settings
from .engines import get_engine
from .index import Chunk
from .llm import ServiceError
from .router import route

# RRF damping constant, from the original Cormack et al. formulation. Insensitive
# across 10-100 for result sets this small; not worth tuning.
RRF_K = 60


def fuse(rankings: list[list[tuple[Chunk, float]]], limit: int | None = None) -> list[tuple[Chunk, float]]:
    """Reciprocal Rank Fusion over several per-query result lists.

    RRF combines by *rank*, not by score, which is what makes it work across paraphrases:
    each rewrite produces cosines on its own scale, and averaging those directly lets one
    confident-but-wrong query dominate. Ranks are comparable; raw cosines are not.

    The reported score stays the dense cosine from whichever query ranked the chunk
    highest, so the number in the UI still means "similarity", not "fused points".
    """
    fused: dict[int, float] = {}
    best_score: dict[int, float] = {}
    by_id: dict[int, Chunk] = {}

    for ranking in rankings:
        for rank, (chunk, score) in enumerate(ranking, 1):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
            best_score[chunk.chunk_id] = max(best_score.get(chunk.chunk_id, -1.0), score)
            by_id[chunk.chunk_id] = chunk

    ordered = sorted(fused.items(), key=lambda kv: -kv[1])
    if limit is not None:
        ordered = ordered[:limit]
    return [(by_id[cid], best_score[cid]) for cid, _ in ordered]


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

    engine = get_engine()
    timings: dict[str, int] = {}

    def reject(reason: str, top_score: float = 0.0) -> dict:
        for key in ("embed_ms", "retrieve_ms"):
            timings.setdefault(key, 0)
        timings["generate_ms"] = 0
        return {
            "answer": rag.refusal(),
            "results": [],
            "verification": {"status": "NO_CITATION", "supported": 0, "total": 0,
                             "citations": []},
            "grounded": False,
            "reason": reason,
            "expanded": [],
            "top_score": round(top_score, 4),
            "timings": timings,
            "query": question,
        }

    # 1. Scope + vocabulary bridging in one call. Cosine scores cannot tell
    #    "how do I write a table" from "write me a quicksort"; a classifier can. And the
    #    instructor says "h1"/"anchor text" where learners say "heading"/"link", so the
    #    same call rewrites the question into lecture vocabulary.
    t0 = time.perf_counter()
    decision = route(question)
    timings["router_ms"] = int((time.perf_counter() - t0) * 1000)
    if not decision.on_topic:
        return reject("off_topic")

    # 2. Embed every rewrite, retrieve per rewrite, fuse by rank.
    queries = decision.queries or [question]
    t1 = time.perf_counter()
    engine = get_engine()
    rankings = engine.search_many(queries, settings.top_k)
    timings["embed_ms"] = int((time.perf_counter() - t1) * 1000)

    t2 = time.perf_counter()
    # Each rewrite contributes top_k candidates; fuse, then keep only top_k overall.
    # Without the cap the union of four lists leaks ~12 citations into the response.
    hits = fuse(rankings, limit=settings.top_k)
    timings["retrieve_ms"] = int((time.perf_counter() - t2) * 1000)

    top_score = hits[0][1] if hits else 0.0
    # The similarity floor is engine-specific: bge-m3 cosines and TF-IDF cosines live
    # on different scales, so a single global threshold would either reject every real
    # question under lexical or accept everything under dense.
    floor = engine.min_similarity if engine.min_similarity is not None else settings.min_similarity
    relevant = [(c, s) for c, s in hits if s >= floor]
    if not relevant:
        return reject("no_match", top_score)

    # 3. Rebuild contiguous windows so the model sees explanations, not clauses.
    # The engine owns expansion too: it knows its own chunk list, and touching
    # get_index() here would reintroduce the joblib dependency on serverless.
    context_chunks: list[Chunk] = engine.expand(relevant)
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
        "expanded": queries[1:],
        "top_score": round(top_score, 4),
        "timings": timings,
        "query": question,
    }


__all__ = ["answer_question", "ServiceError", "fuse"]
