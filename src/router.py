"""Scope routing and query expansion in one model call.

Two jobs happen before retrieval:
  1. decide whether the question is even in scope (off-topic questions must be refused)
  2. turn the learner's words into the instructor's words

The instructor says "anchor text" and "h1"; learners type "link" and "heading tags". That
vocabulary gap is the entire cause of the remaining retrieval misses (see EVALUATION.md),
and paraphrasing the query closes it — measured: recall@4 96.2% -> 100%, MRR 0.894 -> 0.910.

Doing this in one call instead of two means the round-trip replaces the existing scope-gate
call rather than adding to it, so multi-query retrieval costs ~0 extra latency.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .config import settings
from .llm import chat

ROUTER_PROMPT = (
    "You are the router for a web development course Q&A bot over HTML/CSS lecture "
    "transcripts.\n\n"
    "The lectures cover: installing VS Code and setting up a code editor, how websites "
    "work, HTML structure and tags, headings/paragraphs/links, images, lists, tables, "
    "forms and inputs, semantic tags, SEO and core web vitals, media (video/audio), "
    "entities, inline vs block elements, id vs class, and CSS (selectors, box model, "
    "margin, padding, inline/internal/external CSS).\n\n"
    "Do two things and reply with JSON only, no prose, no code fences:\n"
    '{"on_topic": true|false, "queries": ["...", "...", "..."]}\n\n'
    "on_topic: false ONLY if the question is about something none of those lectures could "
    "answer (other school subjects, current events, sports, personal advice, unrelated "
    "programming such as writing a sort algorithm, general knowledge). Tool and setup "
    "questions (VS Code, browsers, dev tools, extensions) are IN SCOPE. When unsure, "
    "choose true — a wrong refusal is worse than a wrong answer.\n\n"
    "queries: if on_topic, exactly 3 rewrites of the question in the vocabulary a programming "
    "instructor would use while teaching it. Vary the angle: one using the technical tag or "
    "property name (e.g. h1, anchor text, td), one phrasing the concept (e.g. making text "
    "bigger, linking to another page), one using synonyms. Short phrases, not sentences. "
    'If on_topic is false, return [].'
)


@dataclass
class Route:
    on_topic: bool
    queries: list[str] = field(default_factory=list)
    raw: str = ""

    @property
    def all_queries(self) -> list[str]:
        """Original first — the learner's own wording is usually the best single query."""
        return self.queries


def _parse(reply: str) -> tuple[bool | None, list[str]]:
    """Tolerate fenced JSON, leading prose, and partial objects."""
    text = reply.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None, []
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None, []
    on_topic = obj.get("on_topic")
    if not isinstance(on_topic, bool):
        on_topic = None
    queries = [str(q).strip() for q in obj.get("queries") or [] if str(q).strip()]
    return on_topic, queries[:3]


def route(question: str) -> Route:
    """Classify scope and expand the query in a single model call.

    Falls back to "in scope, no expansion" if the model returns unusable output: the
    system should still answer with plain dense retrieval rather than fail shut.
    """
    if not settings.relevance_gate:
        return Route(on_topic=True, queries=[question])

    reply = chat(
        [
            {"role": "system", "content": ROUTER_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nJSON:"},
        ],
        temperature=0.0,
        # Enough for a short JSON object plus reasoning-model overhead, not more.
        # 1200 tokens was costing ~4s per call in pure reasoning before the JSON.
        max_tokens=400,
        model=settings.router_model or None,
    )
    on_topic, queries = _parse(reply)

    if on_topic is None:
        # Unparseable: look for a bare verdict before giving up.
        upper = reply.upper()
        if "ON_TOPIC" in upper and "OFF_TOPIC" not in upper:
            on_topic = True
        elif "OFF_TOPIC" in upper:
            on_topic = False
        else:
            on_topic = True

    if not on_topic:
        return Route(on_topic=False, queries=[], raw=reply)

    # Always include the original question in the expansion set.
    unique = [question]
    for query in queries:
        if query.lower() not in {q.lower() for q in unique}:
            unique.append(query)
    return Route(on_topic=True, queries=unique, raw=reply)
