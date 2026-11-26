"""Export the TF-IDF index as npz + json for the serverless (numpy-only) engine.

    python scripts/build_serverless_index.py

Fits sklearn's TfidfVectorizer, exports its vocabulary/idf/CSR arrays, then re-scores
the labelled questions with src/tfidf.py and asserts the scores match sklearn to 1e-5.
If the two implementations ever drift, this fails instead of silently degrading.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

from src.index import get_index  # noqa: E402
from src.tfidf import NumpyTfidf  # noqa: E402


def main() -> int:
    index = get_index()
    chunks = index._chunks
    texts = [c.text for c in chunks]

    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2))
    mat = vec.fit_transform(texts).tocsr().astype(np.float32)

    out_dir = ROOT / "data" / "index"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "tfidf.npz",
        idf=mat.idf_ if hasattr(mat, "idf_") else vec.idf_.astype(np.float32),
        indptr=mat.indptr.astype(np.int32),
        indices=mat.indices.astype(np.int32),
        data=mat.data.astype(np.float32),
        n_rows=np.int64(mat.shape[0]),
    )
    # Vocabulary and stop list as JSON, not numpy object arrays: object arrays require
    # allow_pickle=True on load, and unpickling a deployed artifact is a code-execution
    # surface for no benefit. Shipping sklearn's own stop list keeps parity exact.
    (out_dir / "vocab.json").write_text(json.dumps(vec.vocabulary_), encoding="utf-8")
    stop = sorted(vec.get_stop_words())
    (out_dir / "stopwords.json").write_text(json.dumps(stop), encoding="utf-8")
    (out_dir / "corpus.json").write_text(
        json.dumps(
            [
                {"video": c.video, "title": c.title, "start": c.start,
                 "end": c.end, "text": c.text}
                for c in chunks
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ---- parity check against sklearn on real questions ----
    from scripts.evaluate import ON_TOPIC  # noqa: E402

    mine = NumpyTfidf(out_dir)
    worst = 0.0
    for question, _, _ in ON_TOPIC:
        ref = cosine_similarity(vec.transform([question]), mat).ravel()
        got = mine.score(question)
        worst = max(worst, float(np.abs(ref - got).max()))
    status = "OK" if worst < 1e-5 else "MISMATCH"
    print(f"parity vs sklearn: max abs diff {worst:.2e} [{status}]")

    size_npz = (out_dir / "tfidf.npz").stat().st_size / 1e6
    size_json = (out_dir / "corpus.json").stat().st_size / 1e6
    print(
        f"{mat.shape[0]} windows, {mat.shape[1]} terms, {mat.nnz} nnz\n"
        f"tfidf.npz {size_npz:.2f} MB + corpus.json {size_json:.2f} MB "
        f"= {size_npz + size_json:.2f} MB total"
    )
    return 0 if status == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
