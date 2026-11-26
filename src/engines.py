"""Retrieval engines: dense (bge-m3 via Ollama) or lexical (TF-IDF).

Why two: a serverless host (Vercel) cannot run a 1.2 GB embedding model, and shipping
the 8196x1024 float32 index would not fit either. But the app is worthless if it 503s
on deploy. So retrieval has two interchangeable engines and picks one at runtime:

  dense    bge-m3 embeddings via Ollama. Needs a machine with Ollama running.
           Measured precision@1 88.5%, recall@4 92.3%, MRR 0.904.
  lexical  TF-IDF over the same 536 windows, fitted offline and shipped as a 0.7 MB
           pickle. No service dependency at all. Measured precision@1 80.8%,
           recall@4 92.3%, MRR 0.853.

The lexical engine is a genuine 7.7-point precision loss, not a free fallback — and it is
reported as such in /health and in the UI footer, so nobody mistakes a deployed demo for
the benchmarked system. Selection is explicit via RETRIEVAL_ENGINE, and falls back from
dense to lexical on a recorded failure rather than raising.
"""
from __future__ import annotations

import numpy as np

from .config import settings
from .index import Chunk, get_index, load_chunks_from_corpus


def expand_windows(hits: list[tuple[Chunk, float]], chunks: list[Chunk],
                   window: float | None = None) -> list[Chunk]:
    """Return contiguous time windows around each hit, from any chunk list.

    Engine-agnostic: dense and lexical windows are the same 30-second passages, so the
    expansion rule only needs the chunks, not the retrieval machinery.

    The shipped transcripts are one Whisper segment per clause (median 1.6 s). Feeding
    three of those to the LLM is why a naive design answers "the excerpt does not explain
    how" — it is literally looking at half a sentence.
    """
    radius = settings.context_window_s if window is None else window
    if radius <= 0:
        return [c for c, _ in hits]

    by_video: dict[int, list[Chunk]] = {}
    for chunk in chunks:
        by_video.setdefault(chunk.video, []).append(chunk)

    picked: dict[int, Chunk] = {}
    for chunk, _ in hits:
        for other in by_video.get(chunk.video, []):
            # interval overlap with the padded hit window
            if other.end >= chunk.start - radius and other.start <= chunk.end + radius:
                picked[other.chunk_id] = other
    return sorted(picked.values(), key=lambda c: (c.video, c.start))


class LexicalEngine:
    """TF-IDF cosine over the same window texts. Pure sklearn, no network."""

    name = "lexical"
    # TF-IDF cosines are on a much lower scale than bge-m3's: measured on 26 labelled
    # questions, on-topic top-1 ranges 0.145-0.57 (median 0.288) while dense ranges
    # 0.45-0.92. Reusing the dense floor of 0.42 here rejects nearly every real
    # question as no_match. 0.08 passes all 26 on-topic questions and still blocks the
    # weakest off-topic hits; the LLM router gate is what actually enforces scope.
    min_similarity = 0.08
    precision_at_1 = 0.808

    def __init__(self) -> None:
        from .tfidf import NumpyTfidf

        self._model = NumpyTfidf(settings.root / "data" / "index")
        self._chunks: list[Chunk] = load_chunks_from_corpus()
        if len(self._chunks) != self._model.rows:
            raise ValueError(
                f"lexical index has {self._model.rows} rows but the corpus has "
                f"{len(self._chunks)} windows — rebuild with scripts/build_serverless_index.py"
            )

    def search_many(self, queries: list[str], top_k: int) -> list[list[tuple[Chunk, float]]]:
        out = []
        for query in queries:
            scores = self._model.score(query)
            order = np.argsort(-scores)[:top_k]
            out.append([(self._chunks[i], float(scores[i])) for i in order])
        return out

    def chunks(self) -> list[Chunk]:
        return self._chunks

    def expand(self, hits: list[tuple[Chunk, float]], window: float | None = None) -> list[Chunk]:
        return expand_windows(hits, self._chunks, window)


class DenseEngine:
    """bge-m3 embeddings via Ollama, cosine over the shipped joblib index."""

    name = "dense"
    # bge-m3 cosines; MIN_SIMILARITY (default 0.42) was tuned against these.
    min_similarity = None  # use settings.min_similarity
    precision_at_1 = 0.885

    def search_many(self, queries: list[str], top_k: int) -> list[list[tuple[Chunk, float]]]:
        from .llm import embed_texts

        index = get_index()
        vectors = embed_texts(queries)
        return [index.search(vector, top_k) for vector in vectors]

    def chunks(self) -> list[Chunk]:
        return get_index()._chunks

    def expand(self, hits: list[tuple[Chunk, float]], window: float | None = None) -> list[Chunk]:
        return expand_windows(hits, self.chunks(), window)


_engine = None


def get_engine():
    """Resolve the configured engine, falling back to lexical if dense is unavailable."""
    global _engine
    if _engine is not None:
        return _engine

    choice = (settings.retrieval_engine or "auto").lower()
    if choice in {"lexical", "tfidf"}:
        _engine = LexicalEngine()
        return _engine

    if choice == "dense":
        _engine = DenseEngine()
        return _engine

    # auto: prefer dense, degrade to lexical if Ollama or the big index is missing.
    from .llm import embeddings_ready

    try:
        if embeddings_ready():
            _engine = DenseEngine()
            return _engine
    except Exception:  # noqa: BLE001 - any failure means "dense is not available"
        pass
    try:
        _engine = LexicalEngine()
    except (FileNotFoundError, ValueError, OSError):
        _engine = DenseEngine()  # nothing better available; surface the real error
    return _engine


def engine_report() -> dict:
    """What /health exposes so a deployment is never mistaken for the benchmark."""
    engine = get_engine()
    return {
        "retrieval_engine": engine.name,
        "retrieval_precision_at_1": engine.precision_at_1,
    }


def list_chunks() -> list[Chunk]:
    """The window list behind whichever engine is active.

    Dense reads the joblib index; lexical reads corpus.json. Exposing this keeps the web
    layer from importing pandas/joblib just to count lectures.
    """
    return get_engine().chunks()
