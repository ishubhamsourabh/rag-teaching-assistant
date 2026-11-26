"""Pure-numpy TF-IDF: the serverless-safe lexical engine.

Why reimplement TF-IDF instead of importing sklearn: the serverless bundle budget is
~250 MB and sklearn + scipy + pandas alone are 198 MB. Numpy is 24 MB. The scoring math
is a sparse dot product and a cosine, so it does not need any of them.

Artifacts (built by scripts/build_serverless_index.py, both small):
    data/index/tfidf.npz    vocabulary, idf weights, CSR arrays
    data/index/corpus.json  per-window metadata (video, title, start, end)

Scores are identical to sklearn's TfidfVectorizer with sublinear_tf=True,
stop_words='english', ngram_range=(1,2) — verified by compare in the build script.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r"(?u)\b\w\w+\b")


def tokens(text: str, stop: set[str] | None = None) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if not stop or t not in stop]


def ngrams(text: str, stop: set[str] | None = None) -> list[str]:
    """Unigrams + bigrams, matching ngram_range=(1, 2) after stop-word removal.

    The stop list is supplied by the artifact rather than hardcoded here: sklearn owns
    a 318-word list and any hand-maintained subset silently changes the term set (and
    therefore the scores). Shipping it makes parity exact by construction.
    """
    uni = tokens(text, stop)
    return uni + [f"{a} {b}" for a, b in zip(uni, uni[1:])]


class NumpyTfidf:
    """Load the shipped sparse index and score queries with sublinear TF-IDF."""

    def __init__(self, index_dir: Path):
        data = np.load(index_dir / "tfidf.npz", allow_pickle=False)
        self.vocab: dict[str, int] = json.loads(
            (index_dir / "vocab.json").read_text(encoding="utf-8"))
        self.stop: set[str] = set(json.loads(
            (index_dir / "stopwords.json").read_text(encoding="utf-8")))
        self.idf: np.ndarray = data["idf"]
        self.indptr: np.ndarray = data["indptr"]
        self.indices: np.ndarray = data["indices"]
        self.data: np.ndarray = data["data"]
        self.rows: int = int(data["n_rows"])
        self.corpus: list[dict] = json.loads(
            (index_dir / "corpus.json").read_text(encoding="utf-8"))

    # ---- query side -------------------------------------------------- #
    def _query_vector(self, text: str) -> np.ndarray:
        counts: dict[int, int] = {}
        terms = ngrams(text, self.stop)
        if not terms:
            return np.zeros(self.idf.shape[0], dtype=np.float32)
        for term in terms:
            idx = self.vocab.get(term)
            if idx is None:
                continue
            counts[idx] = counts.get(idx, 0) + 1
        vec = np.zeros(self.idf.shape[0], dtype=np.float32)
        for idx, tf in counts.items():
            # sublinear_tf: 1 + log(tf), then multiply by idf and L2 normalise
            vec[idx] = (1.0 + math.log(tf)) * self.idf[idx]
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec

    def score(self, text: str) -> np.ndarray:
        """Cosine similarity of one query against every window (rows are L2-normalised)."""
        q = self._query_vector(text)
        if not q.any():
            return np.zeros(self.rows, dtype=np.float32)
        # sparse (rows x terms) dot dense (terms,) -> per-row scores
        out = np.zeros(self.rows, dtype=np.float32)
        for i in range(self.rows):
            start, end = self.indptr[i], self.indptr[i + 1]
            cols = self.indices[start:end]
            vals = self.data[start:end]
            out[i] = float(np.dot(vals, q[cols]))
        return out
