# RAG-Based AI Teaching Assistant

Ask a question about the *Sigma Web Development* course; get a grounded answer plus the
exact lecture and timestamp where it is taught, with the player jumping to that moment.

**[Live demo](https://rag-teaching-assistant-steel.vercel.app)** — runs the lexical engine
(no Ollama on serverless, so precision@1 is 80.8% there vs 88.5% on a machine with Ollama).

**Retrieval-augmented generation over 18 lecture transcripts (4.2 hours, 8,196 Whisper
segments). No answer comes from the LLM's own knowledge — only from retrieved transcript
windows, and off-syllabus questions are refused.**

---

## What it does

```
question
   │
   ├─ 1. route + rewrite (one LLM call) ── off-syllabus? → refuse, no retrieval
   │                                        else: 3 rewrites in instructor vocabulary
   │
   ├─ 2. embed all 4 variants (bge-m3, local Ollama)
   │
   ├─ 3. cosine search over 536 transcript windows, per variant
   │
   ├─ 4. Reciprocal Rank Fusion + similarity floor + window expansion
   │
   ├─ 5. grounded answer with citations (video, start, end, score)
   │
   └─ 6. citation verification ── does each cited timestamp actually exist
                                   in a retrieved window?
```

Split-screen UI: lecture list and video player on one side, chat on the other. Every
citation is a button — clicking it seeks the player to that timestamp.

![Split-screen chat and video UI with cited timestamps](docs/screenshot.png)

### Three things this does that most RAG demos don't

| | |
|---|---|
| **Refuses out-of-scope questions** | 12/12 off-topic questions rejected by a classifier, because cosine similarity cannot separate "how do I write a table" from "write me a quicksort" (both score ~0.62). |
| **Bridges lecture vocabulary** | The instructor says "h1" and "anchor text"; learners type "heading tags" and "links". Queries are rewritten into teaching vocabulary and fused by rank — worth +7.7 points of precision@1. |
| **Verifies its own citations** | Every `Video N, m:ss` in an answer is checked against the passages actually retrieved. Correct answers can still cite the wrong lecture; this makes that visible instead of invisible. |

## Quick start

```bash
# 1. services
ollama serve            # or launch the Ollama app
ollama pull bge-m3      # the embedding model (1.2 GB)

# 2. environment
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt

# 3. secrets — copy the template and fill in your key
cp .env.example .env

# 4. run
.venv/Scripts/python.exe run.py
#    -> http://127.0.0.1:5000
```

The repo ships `data/index/embeddings.joblib`, so step 2 is all you need to get a working
app. You do **not** need Whisper, PyTorch, or the source videos.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL` | `https://api.commandcode.ai/provider/v1` | any OpenAI-compatible `/chat/completions` endpoint |
| `LLM_MODEL` | `deepseek/deepseek-v4.1-flash` | model id for answer generation |
| `ROUTER_MODEL` | `deepseek/deepseek-v4.1-flash-fast` | model for scope + rewrite. A fast variant does this structured job just as well and halves its latency (~5.8s → ~2.9s); generation keeps the stronger model |
| `LLM_API_KEY` | — | **required**; `/ask` returns 503 without it |
| `LLM_MAX_TOKENS` | `900` | answer budget. Reasoning models need ≥400 even for one word |
| `EMBED_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `EMBED_MODEL` | `bge-m3` | 1024-dim; must match the index |
| `EMBED_BATCH` | `32` | texts per embed call |
| `TOP_K` | `4` | retrieved citations per answer (also the RRF cap) |
| `MIN_SIMILARITY` | `0.42` | cosine floor; below this a turn is treated as no-match |
| `CONTEXT_WINDOW_S` | `20` | ±seconds of transcript pulled around each hit |
| `MAX_CONTEXT_CHARS` | `7000` | cap on prompt context |
| `RELEVANCE_GATE` | `1` | set `0` to disable scope checking and query rewriting (falls back to single-query dense retrieval) |
| `HOST` / `PORT` | `127.0.0.1` / `5000` | bind address |

## Video playback

The player has two modes, resolved per lecture by `src/sources.py`:

| mode | when | what happens |
|---|---|---|
| **local** | an mp4 exists in `data/videos/` | Flask streams it (HTTP Range supported, so seeking works) |
| **youtube** | no local file | the original lecture is embedded from `youtube-nocookie.com`, cued to the cited second |

```bash
python scripts/fetch_videos.py --limit 3   # 3 lectures, ~120 MB, enough for a demo
python scripts/fetch_videos.py             # all 18, ~450 MB
```

The lecture videos are CodeWithHarry's copyrighted YouTube content, so they are **not in
this repo** — `.gitignore` excludes `data/videos/` and the script fetches them instead.
The YouTube route needs nothing downloaded, so a fresh clone can play all 18 lectures
immediately; the local route is for offline demos and smoother seeking.

`YOUTUBE_IDS` in `src/sources.py` maps lecture → video id in the
[Sigma Web Development playlist](https://www.youtube.com/playlist?list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w).
Durations were checked against the transcript index — lecture 1 matches to 0.03 s, and the
one that differs (lecture 2, +12 s) only has un-transcribed outro music at the end, so every
cited timestamp still lands correctly.

## Deploying to Vercel

The deployed demo runs the same pipeline with a different retrieval engine, because a
serverless function cannot run a 1.2 GB embedding model (and scipy+pandas+sklearn are
198 MB against a ~250 MB limit).

```bash
vercel link --yes --project rag-teaching-assistant
printf '%s' "$YOUR_KEY" | vercel env add LLM_API_KEY production   # never put it in a file
vercel deploy --prod --yes
```

| engine | how | precision@1 | recall@4 | needs |
|---|---|---|---|---|
| `dense` | bge-m3 via Ollama | **88.5%** | 92.3% | a real host with Ollama |
| `lexical` | numpy TF-IDF, 0.43 MB artifact | 80.8% | 92.3% | nothing |

`RETRIEVAL_ENGINE` picks one; the Vercel deployment sets `lexical`. **The deployed demo is a
7.7-point precision loss versus the benchmarked system** — `/health` reports which engine is
live and its precision@1, so the two are never confused.

`src/tfidf.py` is a pure-numpy TF-IDF implementation for this reason; sklearn alone would
not fit. `scripts/build_serverless_index.py` exports the sparse index and asserts score
parity with sklearn to 1e-5. On Vercel the app also detects `VERCEL` and caps the request
budget (25 s) and answer length (450 tokens) so a slow generation returns a shorter answer
instead of being killed with `FUNCTION_INVOCATION_FAILED`.

`.vercelignore` keeps `.env` out of the upload — without it, a local `.env` is packaged
into the function and any `/health`-style endpoint can leak it.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/ask` | `{"query": "...", "history": [...]}` → answer + citations |
| `GET` | `/api/videos` | lecture list with chunk counts and durations |
| `GET` | `/health` | index size, embedding model reachability, LLM key presence |
| `GET` | `/video/<n>.mp4` | streamed lecture video (404 if not present locally) |
| `GET` | `/` | the UI |

```bash
curl -s localhost:5000/ask -H 'Content-Type: application/json' \
  -d '{"query":"what is the css box model"}' | jq '{answer, top: .top_score, refs: [.results[] | "V\(.video) \(.start_hms)-\(.end_hms)"]}'
```

Response:

```json
{
  "answer": "The box model is content + padding + border + margin (Video 18, 1:50–2:20)…",
  "results": [
    {"video": 18, "title": "CSS Box Model - Margin, Padding & Borders",
     "start": 110, "end": 140, "start_hms": "1:50", "end_hms": "2:20",
     "score": 0.9406, "snippet": "…", "video_url": "/video/18.mp4"}
  ],
  "grounded": true, "reason": "ok", "top_score": 0.9406,
  "timings": {"gate_ms": 1150, "embed_ms": 2100, "retrieve_ms": 2, "generate_ms": 3100}
}
```

## Rebuilding the index

Only needed if you change the embedding model or add lectures.

```bash
# whole pipeline from raw video (needs ffmpeg + openai-whisper)
python -m src.ingest.video_to_mp3                 # data/videos  -> data/audios
python -m src.ingest.transcribe --task translate  # data/audios  -> data/jsons
python -m src.ingest.build_index --window 30      # data/jsons   -> data/index

# or just re-embed the transcripts already in data/jsons (no Whisper needed)
python scripts/rebuild_index.py
```

`--window 30` merges Whisper's clause-level segments into 30-second passages. This matters:
at 1.6s segments every query scores ~0.65 against all 8,196 chunks, so ranking becomes
noise and the model has no explanation to work from. See `docs/DESIGN.md`.

## Verifying it works

```bash
python scripts/evaluate.py         # full benchmark -> docs/EVALUATION.md numbers
python scripts/eval_retrieval.py   # quick retrieval-only: recall@k and MRR
python scripts/smoke_test.py       # 9 live end-to-end questions, 6 on-topic + 3 off-topic
```

All exit non-zero on failure, so they work in CI.

**Measured accuracy** (26 on-topic + 12 off-topic labelled questions, LLM-judged):
correctness **1.92/2**, faithfulness **1.96/2**, precision@1 **88.5%**, recall@4 **92.3%**,
off-topic refusal **12/12**, citations verified **100%**, latency p50 **18.9s**.
Full breakdown, the single-query vs multi-query trade-off, and what the benchmark does
*not* measure: [`docs/EVALUATION.md`](docs/EVALUATION.md).

## Layout

```
app.py                  Flask app: routes, error handling, video streaming
run.py                  dev entry point with preflight checks
src/
  config.py             .env -> frozen Settings dataclass
  llm.py                Ollama embed client + OpenAI-compatible chat client
  index.py              VectorIndex: load, normalise, search, window expansion
  router.py             scope decision + query rewrites in one model call
  rag.py                prompt construction, refusal text
  verify.py             citation audit: parses Video/timestamp, checks vs retrieved
  pipeline.py           the full turn: route -> embed -> retrieve -> fuse -> answer -> verify
  ingest/
    video_to_mp3.py     ffmpeg extraction
    transcribe.py       Whisper -> timestamped JSON
    build_index.py      JSON -> embeddings.joblib
web/                    templates + static (no build step, no framework)
data/jsons/             18 transcripts (checked in — the readable source of truth)
data/index/             embeddings.joblib (regenerable)
scripts/                rebuild_index, evaluate, eval_retrieval, smoke_test, experiment_retrieval
docs/DESIGN.md          why the pipeline is shaped this way
docs/EVALUATION.md      measured accuracy, per-question failure analysis
```

## Notes

- Video files are **not** included (copyright). Drop `1.mp4 … 18.mp4` into `data/videos/`
  to enable playback; timestamps and citations still work without them.
- The app degrades honestly: no Ollama → `/ask` returns 503 with a readable message, no API
  key → 503, no video file → the player shows "not available on this machine".
- `.env` is gitignored. Rotate the key if it ever leaves the machine.
