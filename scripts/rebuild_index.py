"""Rebuild the index from the already-shipped JSON transcripts.

Run this if data/index/embeddings.joblib is missing or was built with a
different embedding model. Takes ~10-15 min on CPU with bge-m3 via Ollama.

    python scripts/rebuild_index.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import settings  # noqa: E402
from src.ingest.build_index import build_index  # noqa: E402
from src.llm import embeddings_ready  # noqa: E402


def main() -> int:
    if not embeddings_ready():
        print(f"Ollama / {settings.embed_model} not reachable at {settings.embed_base_url}")
        print("  start the Ollama app, then: ollama pull bge-m3")
        return 2
    print(f"indexing {settings.jsons_dir} -> {settings.index_path}")
    return build_index(settings.jsons_dir, settings.index_path)


if __name__ == "__main__":
    raise SystemExit(main())
