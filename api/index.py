"""Vercel serverless entrypoint.

Vercel looks for a module-level `app` in api/index.py. The real Flask app lives at the
repo root, so this just re-exports it after making the root importable.

Deliberately no `serverless`-specific hacks here beyond that: the pipeline already knows
how to degrade (lexical engine instead of bge-m3, refusal instead of timeout) and reports
what it is doing via /health.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app  # noqa: F401  — Vercel serves this module-level callable
