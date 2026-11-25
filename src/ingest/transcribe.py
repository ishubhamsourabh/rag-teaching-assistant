"""Stage 2: mp3 -> timestamped JSON chunks, via Whisper.

Fixes over the original mp3_to_json.py:
  * transcribed the actual file — the original had `audios/sample.mp3` hardcoded
    inside the loop and overwrote every output with the same transcription
  * the JSON write was commented out, so the script did nothing
  * language / task are CLI flags (the original hardcoded Hindi + translate)
  * per-file resume, so a 20-file batch does not restart from zero
  * chunk windows can merge short Whisper segments (see --window)

Requires the optional heavy deps:  pip install openai-whisper
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def merge_segments(segments: list[dict], window: float) -> list[dict]:
    """Group consecutive Whisper segments into ~`window`-second chunks.

    window <= 0 keeps one chunk per Whisper segment (what the shipped index uses).
    """
    if window <= 0:
        return [
            {"start": float(s["start"]), "end": float(s["end"]), "text": s["text"]}
            for s in segments
        ]

    merged: list[dict] = []
    buf: dict | None = None
    for seg in segments:
        if buf is None:
            buf = {"start": float(seg["start"]), "end": float(seg["end"]), "text": seg["text"]}
            continue
        if float(seg["end"]) - buf["start"] <= window:
            buf["end"] = float(seg["end"])
            buf["text"] = f"{buf['text'].rstrip()} {seg['text'].lstrip()}"
        else:
            merged.append(buf)
            buf = {"start": float(seg["start"]), "end": float(seg["end"]), "text": seg["text"]}
    if buf:
        merged.append(buf)
    for chunk in merged:
        chunk["text"] = " ".join(chunk["text"].split())
    return merged


def transcribe_dir(audio_dir: Path, out_dir: Path, model_name: str, language: str | None,
                   task: str, window: float, force: bool, model=None) -> int:
    audio_files = sorted(audio_dir.glob("*.mp3"))
    if not audio_files:
        print(f"no mp3 files in {audio_dir}")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    if model is None:
        import whisper  # imported late so the rest of the project runs without it

        print(f"loading whisper '{model_name}' …")
        model = whisper.load_model(model_name)

    done = 0
    for i, audio in enumerate(audio_files, start=1):
        target = out_dir / f"{audio.stem}.json"
        if target.exists() and not force:
            print(f"skip  {target.name}")
            continue

        stem = audio.stem
        number, _, title = stem.partition("_")
        if not title:
            number, title = str(i), stem

        t0 = time.perf_counter()
        print(f"transcribe  {audio.name}  ({number}) …", flush=True)
        kwargs = {"language": language, "task": task, "word_timestamps": False, "verbose": False}
        result = model.transcribe(str(audio), **kwargs)

        chunks = merge_segments(result.get("segments", []), window)
        payload = {
            "number": str(int(number)) if number.isdigit() else str(number),
            "title": title,
            "source": audio.name,
            "language": result.get("language", language or "auto"),
            "duration": round(float(chunks[-1]["end"]), 2) if chunks else 0.0,
            "chunks": [
                {"number": str(int(number)) if number.isdigit() else str(number),
                 "title": title,
                 "start": round(c["start"], 2),
                 "end": round(c["end"], 2),
                 "text": c["text"]}
                for c in chunks
            ],
            "text": result.get("text", "").strip(),
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  ok  {len(chunks)} chunks in {time.perf_counter() - t0:.0f}s -> {target.name}")
        done += 1
    return 0 if done or True else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Transcribe lecture audio to timestamped JSON")
    ap.add_argument("--audios", type=Path, default=ROOT / "data" / "audios")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "jsons")
    ap.add_argument("--model", default="large-v2", help="tiny|base|small|medium|large-v2|large-v3")
    ap.add_argument("--language", default=None, help="ISO code e.g. hi, en — omit to auto-detect")
    ap.add_argument("--task", default="transcribe", choices=["transcribe", "translate"],
                    help="translate renders any source language into English")
    ap.add_argument("--window", type=float, default=0.0,
                    help="merge Whisper segments into ~N-second chunks (0 = one chunk per segment)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    return transcribe_dir(args.audios, args.out, args.model, args.language, args.task,
                          args.window, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
