"""Prompt construction and grounded answer generation."""
from __future__ import annotations

from .config import settings
from .index import Chunk
from .llm import chat

SYSTEM_PROMPT = (
    "You are the teaching assistant for a web development video course. "
    "You answer questions using ONLY the lecture transcript excerpts supplied in the user turn. "
    "You never invent lecture content, video numbers, or timestamps. "
    "The transcripts come from speech recognition, so they are informal and sometimes "
    "ungrammatical — read through the noise and summarise what the instructor actually teaches. "
    "If the excerpts genuinely do not cover the question, say so in one sentence and name the "
    "closest lecture that does. Never answer from outside knowledge. "
    "Keep answers tight: 2-4 sentences or a short list, then point the learner to the exact "
    "video and timestamp. Only cite timestamps that appear in the excerpts you were given; "
    "never estimate or round a timestamp into one you were not shown."
)

GATE_PROMPT = (
    "You are a strict relevance filter for a web development course Q&A bot. "
    "The course lectures cover: HTML (structure, tags, forms, media, semantic tags, SEO) and "
    "CSS (selectors, box model, spacing, layout), plus general web-dev setup. "
    "Reply with exactly one word: ON_TOPIC if the question asks about something those lectures "
    "could plausibly answer; OFF_TOPIC if it asks about anything else (other school subjects, "
    "current events, sports, personal advice, unrelated programming like writing a sort "
    "algorithm, general knowledge)."
)


def is_on_topic(question: str) -> bool:
    """One-word LLM relevance check, run before the expensive answer call.

    Cosine similarity cannot separate "write me a quicksort" from "how do I write
    a table" — both are short technical questions full of programming vocabulary
    and both score ~0.62 against this transcript. Classification is the reliable
    gate; it costs about a second.
    """
    if not settings.relevance_gate:
        return True
    reply = chat(
        [
            {"role": "system", "content": GATE_PROMPT},
            {"role": "user", "content": f"Question: {question}"},
        ],
        temperature=0.0,
        max_tokens=400,  # reasoning models spend tokens thinking before answering
    )
    return "ON_TOPIC" in reply.upper().replace(" ", "_")


def build_context(chunks: list[Chunk]) -> str:
    """Render retrieved chunks as contiguous, time-labelled transcript blocks.

    Consecutive chunks within 2s of each other merge into one block so the model
    sees a flowing passage instead of dozens of two-second fragments.
    """
    blocks: list[str] = []
    used = 0
    current: list[Chunk] = []

    def flush() -> None:
        nonlocal used
        if not current:
            return
        head, tail = current[0], current[-1]
        body = " ".join(c.text for c in current)
        block = (
            f"[Video {head.video} — {head.title} — {_fmt(head.start)} to {_fmt(tail.end)}]\n{body}"
        )
        if used + len(block) > settings.max_context_chars:
            return
        blocks.append(block)
        used += len(block)

    for chunk in chunks:
        if current and (chunk.video != current[-1].video or chunk.start - current[-1].end > 2.0):
            flush()
            current = []
        current.append(chunk)
    flush()
    return "\n\n".join(blocks)


def _fmt(seconds: float) -> str:
    total = int(round(seconds))
    m, s = divmod(total, 60)
    return f"{m}:{s:02d}"


def build_messages(question: str, chunks: list[Chunk], history: list[dict] | None = None) -> list[dict]:
    video_list = sorted({c.video for c in chunks})
    user_turn = (
        "Lecture transcript excerpts retrieved for this question "
        f"(videos: {', '.join(str(v) for v in video_list)}):\n\n"
        f"{build_context(chunks)}\n\n"
        "---\n"
        f"Learner's question: {question}\n\n"
        "Answer as the course TA. Cite the video number and timestamp range for each claim you "
        "make, e.g. \"Video 7, 4:12–5:30\". If the excerpts do not answer the question, say the "
        "course material does not cover it — do not guess."
    )
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (history or [])[-4:]:
        role = turn.get("role")
        content = str(turn.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[:1500]})
    messages.append({"role": "user", "content": user_turn})
    return messages


def generate_answer(question: str, chunks: list[Chunk], history: list[dict] | None = None) -> str:
    # Serverless has a hard request wall, so cap the answer length there: a shorter
    # answer returns in time instead of being killed mid-flight.
    budget = 450 if settings.serverless else None
    return chat(build_messages(question, chunks, history), max_tokens=budget)


def refusal() -> str:
    """Deterministic reply for off-syllabus questions — no answer call needed."""
    return (
        "That's outside what this course's lectures cover, so I can't answer it from the "
        "material I have. I'm grounded in the web development lecture transcripts only — "
        "ask me about HTML, CSS, or anything else in the video list on the left."
    )
