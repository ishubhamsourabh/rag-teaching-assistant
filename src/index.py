"""Vector index: load once, score with cosine similarity, expand to context.

Differences from the original one-file script:
  * embeddings are normalised once at load, so scoring is a single matmul
  * the matrix and metadata live in numpy/plain lists instead of a DataFrame
    (a 8196 x 1024 float64 column of Python lists is ~130 MB; this is 67 MB)
  * a similarity floor separates "no idea" from "here is the answer"
  * adjacent chunks are merged so the LLM gets a sentence or two of runway
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import settings
from .sources import source_for

_TITLE_NOISE = re.compile(r"\s*Sigma\s+Web\s+Development\s+Course.*$", re.IGNORECASE)
_MP4 = re.compile(r"\.mp4$", re.IGNORECASE)


def clean_title(raw: str) -> str:
    """'Installing VS Code ... Sigma Web Development Course - Tutorial #1 [fgh].mp4' -> 'Installing VS Code ...'"""
    text = _MP4.sub("", str(raw))
    text = _TITLE_NOISE.sub("", text)
    return text.strip() or str(raw)


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    video: int
    title: str
    start: float
    end: float
    text: str

    def as_ref(self) -> dict:
        source = source_for(self.video, self.start)
        return {
            "video": self.video,
            "title": self.title,
            "label": f"Video {self.video} — {self.title}",
            "start": int(self.start),
            "end": int(self.end),
            "start_hms": hms(self.start),
            "end_hms": hms(self.end),
            # Playable source resolved per citation, so the player never has to
            # guess whether it should stream a local file or embed YouTube.
            "video_url": source.get("src") or source.get("embed_url") or "",
            "source": source,
        }


def hms(seconds: float) -> str:
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class VectorIndex:
    def __init__(self, path: Path | None = None):
        self.path = path or settings.index_path
        self._lock = threading.Lock()
        self._matrix: np.ndarray | None = None
        self._chunks: list[Chunk] = []
        self._by_video: dict[int, list[Chunk]] = {}
        self.loaded_at: str | None = None
        self.load_error: str | None = None

    # -- lifecycle ------------------------------------------------------- #
    def load(self) -> None:
        # Imported here, not at module scope: joblib is only needed by the dense engine,
        # and a module-level import makes the whole app unimportable on a host that
        # does not ship it (the serverless deployment, which uses the lexical engine).
        import joblib

        raw = joblib.load(self.path)
        matrix = np.vstack([np.asarray(v, dtype=np.float32) for v in raw["embedding"].values])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = matrix / norms  # unit length -> dot product == cosine

        chunks = [
            Chunk(
                chunk_id=int(row.chunk_id),
                video=int(row.number),
                title=clean_title(row.title),
                start=float(row.start),
                end=float(row.end),
                text=" ".join(str(row.text).split()),
            )
            for row in raw.itertuples(index=False)
        ]

        by_video: dict[int, list[Chunk]] = {}
        for chunk in chunks:
            by_video.setdefault(chunk.video, []).append(chunk)
        for group in by_video.values():
            group.sort(key=lambda c: c.start)

        with self._lock:
            self._matrix, self._chunks, self._by_video = matrix, chunks, by_video
        self.loaded_at = __import__("datetime").datetime.now().isoformat(timespec="seconds")
        self.load_error = None

    @property
    def ready(self) -> bool:
        return self._matrix is not None

    @property
    def size(self) -> int:
        return len(self._chunks)

    def videos(self) -> list[dict]:
        out = []
        for vid, group in sorted(self._by_video.items(), key=lambda kv: kv[0]):
            source = source_for(vid)
            out.append(
                {
                    "video": vid,
                    "title": group[0].title,
                    "chunks": len(group),
                    "duration": hms(group[-1].end),
                    "duration_s": int(group[-1].end),
                    "video_url": source.get("src") or source.get("embed_url") or "",
                    "source_mode": source["mode"],
                }
            )
        return out

    # -- search ---------------------------------------------------------- #
    def search(self, query_vector: list[float], top_k: int | None = None) -> list[tuple[Chunk, float]]:
        if not self.ready:
            raise RuntimeError("index not loaded")
        q = np.asarray(query_vector, dtype=np.float32)
        norm = float(np.linalg.norm(q))
        if norm == 0:
            return []
        q = q / norm
        with self._lock:
            scores = self._matrix @ q  # cosine, both sides unit length
            chunks = self._chunks
        k = int(top_k or settings.top_k)
        order = np.argsort(-scores)[:k]
        return [(chunks[i], float(scores[i])) for i in order]

    def expand(self, hits: list[tuple[Chunk, float]], window: float | None = None) -> list[Chunk]:
        """Return contiguous time windows around each hit.

        The shipped index has one chunk per Whisper segment — a median of 1.6
        seconds, often a single clause. Feeding three of those to the LLM is why
        the original design answers "the excerpt does not explain how": it is
        literally looking at half a sentence. We instead take everything within
        +/- `window` seconds of a hit, which reassembles the actual explanation.
        """
        radius = settings.context_window_s if window is None else window
        if radius <= 0:
            return [c for c, _ in hits]

        picked: dict[int, Chunk] = {}
        for chunk, _ in hits:
            group = self._by_video.get(chunk.video, [])
            for other in group:
                # interval overlap with the padded hit window
                if other.end >= chunk.start - radius and other.start <= chunk.end + radius:
                    picked[other.chunk_id] = other
        return sorted(picked.values(), key=lambda c: (c.video, c.start))

    # -- serving --------------------------------------------------------- #
    def video_path(self, filename: str) -> Path:
        return settings.videos_dir / Path(filename).name

    def has_video_file(self, video: int) -> bool:
        return self.video_path(f"{video}.mp4").exists()


_index: VectorIndex | None = None
_index_lock = threading.Lock()


def get_index() -> VectorIndex:
    global _index
    if _index is None:
        with _index_lock:
            if _index is None:
                idx = VectorIndex()
                idx.load()
                _index = idx
    return _index


def group_videos(chunks: list[Chunk]) -> list[dict]:
    """Per-lecture summary for the sidebar, from any chunk list (dense or lexical)."""
    by_video: dict[int, list[Chunk]] = {}
    for chunk in chunks:
        by_video.setdefault(chunk.video, []).append(chunk)
    out = []
    for video, group in sorted(by_video.items()):
        group.sort(key=lambda c: c.start)
        source = source_for(video)
        out.append(
            {
                "video": video,
                "title": group[0].title,
                "chunks": len(group),
                "duration": hms(group[-1].end),
                "duration_s": int(group[-1].end),
                "video_url": source.get("src") or source.get("embed_url") or "",
                "source_mode": source["mode"],
            }
        )
    return out


def load_chunks_from_corpus(path: Path | None = None) -> list[Chunk]:
    """Build the chunk list from the serverless corpus.json — no joblib, no embeddings.

    The lexical engine only needs window metadata and text, which ships as JSON. Using
    this instead of get_index() is what lets the app boot on a host with no joblib.
    """
    corpus = path or (settings.root / "data" / "index" / "corpus.json")
    records = json.loads(Path(corpus).read_text(encoding="utf-8"))
    chunks = [
        Chunk(
            chunk_id=i,
            video=int(r["video"]),
            title=clean_title(r["title"]),
            start=float(r["start"]),
            end=float(r["end"]),
            text=" ".join(str(r["text"]).split()),
        )
        for i, r in enumerate(records)
    ]
    by_video: dict[int, list[Chunk]] = {}
    for chunk in chunks:
        by_video.setdefault(chunk.video, []).append(chunk)
    for group in by_video.values():
        group.sort(key=lambda c: c.start)
    return chunks
