"""Start the RAG Teaching Assistant web server.

    python run.py

Equivalent to `python app.py`, but checks dependencies and services first so
failures are readable instead of a stack trace.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

REQUIRED = ["flask", "flask_cors", "dotenv", "requests", "numpy"]
OPTIONAL = ["pandas", "joblib", "sklearn"]  # only for the dense engine's joblib index


def check_dependencies() -> bool:
    missing = []
    for module in REQUIRED:
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    if missing:
        print("missing Python packages:", ", ".join(missing))
        print("  install with:  .venv/Scripts/python.exe -m pip install -r requirements.txt")
        return False
    return True


def main() -> int:
    if not check_dependencies():
        return 1

    from src.config import settings
    from src.llm import embeddings_ready

    if not settings.index_path.exists():
        print(f"index not found: {settings.index_path}")
        print("  build it with:  python scripts/rebuild_index.py")
        return 1

    if not settings.llm_api_key:
        print("warning: LLM_API_KEY is empty in .env — /ask will return 503")
    if not embeddings_ready():
        print(f"warning: Ollama / {settings.embed_model} not reachable at {settings.embed_base_url}")
        print("  start the Ollama app and run:  ollama pull bge-m3")

    print(f"\n  RAG Teaching Assistant  ->  http://{settings.host}:{settings.port}\n")

    from app import app

    app.run(host=settings.host, port=settings.port, debug=settings.debug, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
