"""Central configuration, loaded once from .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # paths
    root: Path = ROOT
    index_path: Path = field(default_factory=lambda: ROOT / "data" / "index" / "embeddings.joblib")
    jsons_dir: Path = field(default_factory=lambda: ROOT / "data" / "jsons")
    videos_dir: Path = field(default_factory=lambda: ROOT / "data" / "videos")

    # llm (OpenAI-compatible)
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "https://api.commandcode.ai/provider/v1").rstrip("/"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "deepseek/deepseek-v4.1-flash"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    llm_timeout: int = field(default_factory=lambda: _int("LLM_TIMEOUT", 120))
    llm_max_tokens: int = field(default_factory=lambda: _int("LLM_MAX_TOKENS", 900))
    # The router only classifies and rewrites — a short, structured job that a fast
    # variant does just as well. Generation is where quality matters. Measured:
    # the fast variant halves router latency (~5.8s -> ~3.0s) with valid JSON.
    router_model: str = field(default_factory=lambda: os.getenv("ROUTER_MODEL", ""))
    # Serverless functions are killed at ~10-60s. Detect rather than discover at runtime.
    serverless: bool = field(default_factory=lambda: bool(
        os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME") or os.getenv("NETLIFY")))

    # embeddings (ollama)
    embed_base_url: str = field(default_factory=lambda: os.getenv("EMBED_BASE_URL", "http://localhost:11434").rstrip("/"))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "bge-m3"))
    embed_timeout: int = field(default_factory=lambda: _int("EMBED_TIMEOUT", 60))
    embed_batch: int = field(default_factory=lambda: _int("EMBED_BATCH", 32))

    # retrieval
    top_k: int = field(default_factory=lambda: _int("TOP_K", 4))
    min_similarity: float = field(default_factory=lambda: _float("MIN_SIMILARITY", 0.42))
    context_window_s: float = field(default_factory=lambda: _float("CONTEXT_WINDOW_S", 20.0))
    max_context_chars: int = field(default_factory=lambda: _int("MAX_CONTEXT_CHARS", 7000))
    relevance_gate: bool = field(default_factory=lambda: os.getenv("RELEVANCE_GATE", "1") not in {"0", "false", "False"})
    # auto | dense | lexical. auto prefers bge-m3 and degrades to TF-IDF when no Ollama.
    retrieval_engine: str = field(default_factory=lambda: os.getenv("RETRIEVAL_ENGINE", "auto"))

    # server
    host: str = field(default_factory=lambda: os.getenv("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _int("PORT", 5000))
    debug: bool = field(default_factory=lambda: os.getenv("FLASK_DEBUG", "0") in {"1", "true", "True"})


settings = Settings()
