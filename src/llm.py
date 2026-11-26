"""Fault-tolerant clients for the two model services.

Both raise ServiceError with a human-readable message on failure so the web layer
can return 503 instead of a stack trace (the original code called r.json()
blindly and crashed whenever Ollama was not running).
"""
from __future__ import annotations

from typing import Sequence

import requests

from .config import settings


class ServiceError(RuntimeError):
    """A downstream model service failed in a way the user should see."""

    def __init__(self, service: str, detail: str):
        super().__init__(f"{service}: {detail}")
        self.service = service
        self.detail = detail


# --------------------------------------------------------------------------- #
# Embeddings (Ollama)
# --------------------------------------------------------------------------- #
def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Embed a batch of strings with the local Ollama model.

    Returns one vector per input, in order. Vectors are NOT normalised here;
    the index normalises once at load time.
    """
    if not texts:
        return []
    out: list[list[float]] = []
    batch = max(1, settings.embed_batch)
    for start in range(0, len(texts), batch):
        chunk = list(texts[start : start + batch])
        try:
            resp = requests.post(
                f"{settings.embed_base_url}/api/embed",
                json={"model": settings.embed_model, "input": chunk},
                timeout=settings.embed_timeout,
            )
        except requests.RequestException as exc:
            raise ServiceError(
                "embeddings",
                f"cannot reach Ollama at {settings.embed_base_url} — is `ollama serve` running? ({exc})",
            ) from exc
        if resp.status_code != 200:
            raise ServiceError("embeddings", f"HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            vectors = resp.json()["embeddings"]
        except (ValueError, KeyError) as exc:
            raise ServiceError("embeddings", f"unexpected payload: {resp.text[:300]}") from exc
        if len(vectors) != len(chunk):
            raise ServiceError("embeddings", f"asked for {len(chunk)} vectors, got {len(vectors)}")
        out.extend(vectors)
    return out


def embed_query(text: str) -> list[float]:
    vectors = embed_texts([text])
    if not vectors:
        raise ServiceError("embeddings", "empty response for query")
    return vectors[0]


def embeddings_ready() -> bool:
    """Cheap health probe used by /health."""
    try:
        resp = requests.get(f"{settings.embed_base_url}/api/tags", timeout=4)
        if resp.status_code != 200:
            return False
        names = {m.get("name", "") for m in resp.json().get("models", [])}
        return any(n == settings.embed_model or n.startswith(settings.embed_model + ":") for n in names)
    except (requests.RequestException, ValueError):
        return False


# --------------------------------------------------------------------------- #
# Chat completion (OpenAI-compatible)
# --------------------------------------------------------------------------- #
def chat(messages: list[dict], *, temperature: float = 0.2, max_tokens: int | None = None,
         model: str | None = None, timeout: int | None = None) -> str:
    if not settings.llm_api_key:
        raise ServiceError("llm", "LLM_API_KEY is missing from .env")
    payload = {
        "model": model or settings.llm_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens or settings.llm_max_tokens,
    }
    # Serverless has a hard wall (Vercel ~10-60s per request). Fail with a readable
    # error well inside it rather than being killed with FUNCTION_INVOCATION_FAILED.
    budget = timeout or (
        min(settings.llm_timeout, 25) if settings.serverless else settings.llm_timeout
    )
    try:
        resp = requests.post(
            f"{settings.llm_base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.llm_api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=budget,
        )
    except requests.RequestException as exc:
        raise ServiceError("llm", f"cannot reach {settings.llm_base_url} ({exc})") from exc

    if resp.status_code != 200:
        raise ServiceError("llm", f"HTTP {resp.status_code}: {resp.text[:400]}")
    try:
        data = resp.json()
        message = data["choices"][0]["message"]
    except (ValueError, KeyError, IndexError) as exc:
        raise ServiceError("llm", f"unexpected payload: {resp.text[:400]}") from exc

    content = (message.get("content") or "").strip()
    if content:
        return content
    # Reasoning models occasionally return only reasoning_content when they run
    # out of token budget; surface something rather than an empty bubble.
    reasoning = (message.get("reasoning_content") or "").strip()
    if reasoning:
        return reasoning
    finish = data["choices"][0].get("finish_reason")
    raise ServiceError("llm", f"empty completion (finish_reason={finish}); raise LLM_MAX_TOKENS")
