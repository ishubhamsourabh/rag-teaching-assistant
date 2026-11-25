"""Stage 3: JSON transcripts -> embeddings.joblib.

Fixes over the original create_embedding_of_json.py:
  * verifies the embedding count per file before writing anything
  * batches through the shared client (retries, timeout, clear errors)
  * writes atomically — a crashed run cannot leave a half-written index
  * skips chunks whose text is empty or duplicated
  * prints progress and a per-file chunk count
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.config import settings  # noqa: E402
from src.llm import ServiceError, embed_texts  # noqa: E402

COLUMNS = ["number", "title", "start", "end", "text", "chunk_id", "embedding"]


def merge_into_windows(chunks: list[dict], window_s: float) -> list[dict]:
    """Merge consecutive Whisper segments into ~window_s windows.

    Whisper emits a segment per clause (median 1.6s in the shipped transcripts).
    Embedding those individually makes every query score ~0.65 against all 8,000
    of them, so ranking is near-random and one-sentence fragments carry no answer.
    Merging to ~30s windows gives the embedder a real passage to match and gives
    the LLM something it can actually explain from. window_s=0 keeps segments.
    """
    if window_s <= 0:
        return [
            {
                "start": float(c["start"]),
                "end": float(c["end"]),
                "text": " ".join(str(c.get("text", "")).split()),
            }
            for c in chunks
        ]

    out: list[dict] = []
    buf: list[dict] = []
    for chunk in chunks:
        if buf and float(chunk["end"]) - float(buf[0]["start"]) > window_s:
            out.append(
                {
                    "start": float(buf[0]["start"]),
                    "end": float(buf[-1]["end"]),
                    "text": " ".join(" ".join(str(c.get("text", "")).split()) for c in buf).strip(),
                }
            )
            buf = []
        buf.append(chunk)
    if buf:
        out.append(
            {
                "start": float(buf[0]["start"]),
                "end": float(buf[-1]["end"]),
                "text": " ".join(" ".join(str(c.get("text", "")).split()) for c in buf).strip(),
            }
        )
    return [c for c in out if len(c["text"]) >= 3]


def build_index(jsons_dir: Path, out_path: Path, window_s: float = 30.0) -> int:
    files = sorted(jsons_dir.glob("*.json"))
    if not files:
        print(f"no JSON transcripts in {jsons_dir}")
        return 1

    rows: list[dict] = []
    seen_text: set[str] = set()
    chunk_id = 0
    started = time.perf_counter()

    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        segments = payload.get("chunks") or []
        if not segments:
            print(f"skip  {path.name} (no chunks)")
            continue

        windows = merge_into_windows(segments, window_s)
        number = str(payload.get("number") or segments[0].get("number", ""))
        title = str(payload.get("title") or segments[0].get("title", ""))

        texts, metas = [], []
        for window in windows:
            text = window["text"]
            key = f"{number}:{round(window['start'], 1)}:{text[:120]}"
            if key in seen_text:
                continue
            seen_text.add(key)
            texts.append(text)
            metas.append(window)

        print(f"embed  {path.name}: {len(segments)} segs -> {len(texts)} windows …",
              end="", flush=True)
        t0 = time.perf_counter()
        vectors = embed_texts(texts)
        if len(vectors) != len(texts):
            print(f" FAILED (asked {len(texts)}, got {len(vectors)})")
            return 1

        for meta, text, vector in zip(metas, texts, vectors):
            rows.append(
                {
                    "number": number,
                    "title": title,
                    "start": meta["start"],
                    "end": meta["end"],
                    "text": text,
                    "chunk_id": chunk_id,
                    "embedding": vector,
                }
            )
            chunk_id += 1
        print(f" {time.perf_counter() - t0:.0f}s")

    if not rows:
        print("nothing to index")
        return 1

    df = pd.DataFrame.from_records(rows, columns=COLUMNS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".joblib.tmp")
    joblib.dump(df, tmp)
    os.replace(tmp, out_path)  # atomic swap: never a partial index on disk

    elapsed = time.perf_counter() - started
    size_mb = out_path.stat().st_size / 1e6
    print(
        f"\ndone: {len(df):,} chunks · {df['number'].nunique()} lectures · "
        f"{size_mb:.0f} MB · {elapsed:.0f}s -> {out_path}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the embeddings index from JSON transcripts")
    ap.add_argument("--jsons", type=Path, default=settings.jsons_dir)
    ap.add_argument("--out", type=Path, default=settings.index_path)
    ap.add_argument("--window", type=float, default=30.0,
                    help="merge Whisper segments into ~N-second windows (0 = keep raw segments)")
    args = ap.parse_args()
    try:
        return build_index(args.jsons, args.out, args.window)
    except ServiceError as exc:
        print(f"\nembedding service error: {exc}\n", file=sys.stderr)
        print("hint: start Ollama and run `ollama pull bge-m3`", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
