# Design notes

Why the pipeline looks the way it does. Each section records a decision that the
straightforward implementation gets wrong, and the measurement that forced it.

## 1. Chunk granularity dominates retrieval quality

The shipped index had **8,196 chunks over 4.2 hours** — one chunk per Whisper segment,
median **1.6 seconds**. That is roughly one clause each.

Measured against a hand-built query set, at segment granularity:

| metric | value |
|---|---|
| on-topic top-1 cosine | 0.63 – 0.92 |
| off-topic top-1 cosine | 0.47 – 0.71 |
| best non-target lecture vs. target lecture | frequently within 0.02 |

At this granularity the target lecture for *"how do I create a form in HTML"* (lecture 7)
ranked **14th of 18**. The forms lecture was in the index; the embeddings just could not
distinguish it from 13 other lectures that also mention the word "form".

Rebuilding with `--window 30` merges segments into 536 thirty-second passages. The
embedder now sees a topic-sized unit rather than a fragment, and the answer generator sees
a passage it can paraphrase instead of half a sentence.

**Rule: chunk to the size of a coherent explanation, not to the size of the ASR unit.**

## 2. Cosine similarity cannot enforce scope

The obvious off-topic guard is a similarity floor. It does not work here:

| query | top-1 cosine |
|---|---|
| `how do i make a table in html` (on-topic) | 0.825 |
| `how do i file my income tax return` (off-topic) | 0.627 |
| `write me a python quicksort function` (off-topic) | 0.616 |
| `how do i create a form in html` (on-topic) | 0.729 |

A short technical question about an unrelated domain shares vocabulary and register with
the lecture transcripts, so it lands inside the on-topic distribution. Raising the floor to
exclude quicksort also excludes real questions about forms.

Two mechanisms instead:

1. **An LLM relevance classifier** — one word, `ON_TOPIC` / `OFF_TOPIC`, run *before*
   retrieval. Costs ~1.5s, and it is the only component that actually understands what the
   question is asking. A false rejection is worse than a false acceptance, so the prompt
   biases toward `ON_TOPIC` and the answer prompt separately instructs "if these excerpts do
   not answer the question, say so".
2. **A similarity floor at 0.55** as a backstop for questions that clear the classifier but
   match nothing.

**Rule: semantic similarity measures topic proximity, not question answerability. Use a
classifier for scope, similarity for ranking.**

## 3. Retrieval returns fragments; the generator needs windows

Even with good ranking, a single 30s hit can land mid-explanation. `VectorIndex.expand()`
pulls every chunk overlapping ±`CONTEXT_WINDOW_S` seconds of each hit, then
`rag.build_context()` merges contiguous chunks into flowing blocks with one time label per
block:

```
[Video 18 — CSS Box Model - Margin, Padding & Borders — 1:50 to 2:40]
everything in css is a box ... padding sits outside the content ...
```

One label per passage, not one per clause — fewer tokens, and the timestamps the model
cites are ranges a human can actually act on.

## 3a. Hybrid retrieval was tested and rejected

The obvious upgrade for the two remaining retrieval misses (heading tags landing in the
semantic-tags lecture, links landing in lecture 2) is hybrid dense + BM25. Implemented and
measured over the 26-question labelled set:

| dense weight | lexical weight | precision@1 | recall@4 | MRR |
|---|---|---|---|---|
| 1.0 | 0.0 | **84.6%** | 96.2% | **0.894** |
| 0.7 | 0.3 | 84.6% | 96.2% | 0.878 |
| 0.5 | 0.5 | 80.8% | 96.2% | 0.865 |
| 0.3 | 0.7 | 80.8% | 96.2% | 0.869 |
| 0.0 | 1.0 | 73.1% | 96.2% | 0.833 |

Lexical matching never helps and monotonically hurts — the instructor says "h1" and
"anchor text", learners type "heading" and "link", so term overlap adds noise rather than
signal. Not shipped. The misses it was meant to fix need a cross-encoder reranker (which
matches on meaning, not terms), or better transcripts.

**Rule: measure the upgrade before keeping it. A plausible technique that loses on your
data is a finding, not a draft.**

## 4. Fail loudly at the boundary, never leak a traceback

The original `process_incoming_frontend.py` called `r.json()['embeddings']` with no status
check. If Ollama was not running the app returned a 500 with a stack trace, and the frontend
showed nothing.

Now every downstream failure raises `ServiceError` with a sentence a user can act on
("cannot reach Ollama at http://localhost:11434 — is `ollama serve` running?") and `/ask`
maps it to **503**. Unexpected exceptions become **500** with the exception type only, and
the detail goes to the server log. `/health` exposes the same state up front, and the UI
shows it in the sidebar footer.

## 5. Numbers, not adjectives

Three scripts exist so claims can be checked rather than asserted:

- `scripts/evaluate.py` — the full benchmark: retrieval (recall@k, precision@k, MRR, nDCG@k),
  citation accuracy, LLM-judged faithfulness and correctness, scope-gate confusion matrix,
  latency percentiles. Writes `data/eval_results.json`.
- `scripts/eval_retrieval.py` — quick retrieval-only check, for fast iteration on chunking.
- `scripts/smoke_test.py` — 9 live questions, 6 answerable and 3 that must be refused,
  asserting the *behaviour* (grounded vs. refused) rather than exact wording.

All exit non-zero on failure.

### Two judge bugs worth remembering

**The judge must see the same context the generator saw.** The first benchmark graded
answers against the 320-character snippets shown in the UI rather than the full retrieved
passage. Answers were scored correctness=2, faithfulness=0 — "correct but unsupported" —
which is nonsense: the support existed, it had just been truncated before the judge read
it. The pipeline now returns the exact context text it built, and the judge grades that.
Faithfulness went from mostly 0–1 to consistently 2 with no change to the generator.

**A reasoning model needs a budget for its reasoning.** The judge was asked for a two-line
verdict with `max_tokens=16`. It spent every token thinking aloud ("We need answer exactly
one word… ON_TOP") and never emitted the verdict, so parsing failed on most rows. The fix
is a budget large enough to think *and* answer (3000), plus a stricter retry that appends
"Output ONLY these two lines, no reasoning". Both the relevance gate and the judge needed
this; it is a property of reasoning models, not of one prompt.

## Known limits

- **Transcription noise.** Whisper `large-v2` on Hindi-accented English produced run-on and
  mis-heard text. The prompt tells the model to read through it, but retrieval quality is
  capped by transcript quality.
- **The index is static.** Adding a lecture means re-running the ingest chain. No incremental
  upsert yet.
- **Single-vector retrieval.** Hybrid BM25 was measured and rejected (§3a). A cross-encoder
  rerank over the top 20 is the untested next step.
- **Two retrieval misses remain** and they are vocabulary gaps, not ranking bugs: the
  instructor says "h1" and "anchor text" where learners ask about "heading tags" and
  "links". A reranker or a synonym-expanded query would address them; neither is implemented.
- **No conversation state on the server.** History is client-supplied per request, capped at
  the last two turns.
- **This is a demo, not a deployment.** Flask dev server, no auth, no rate limiting, no
  per-user quota. Put it behind a reverse proxy and an auth layer before exposing it.

## 6. Citation verification — the distinctive part

Full marks on correctness does not mean the learner can act on the answer. Measured in
`EVALUATION.md`: "how do I use heading tags" gets a correct, faithful answer that cites
**lecture 11** when the topic is taught in **lecture 4**. Trusting the model's own citation
is what makes that invisible.

`src/verify.py` parses every `Video N, m:ss–m:ss` out of the answer and checks it against the
passages actually retrieved, in both directions:

| status | meaning |
|---|---|
| `SUPPORTED` | the cited lecture *and* timestamp match a retrieved window |
| `PARTIAL` | some citations match, some do not |
| `UNVERIFIED` | the model cited a lecture it was never given |
| `NO_CITATION` | the answer makes claims but points at nothing |

The tolerance is 45 s because models round timestamps when quoting them — a citation 20 s
off a retrieved window is honest, one naming a lecture that was never retrieved is not.

This is a **grounding** check, not a correctness check. It cannot tell you the answer is
right. It tells you whether you can go and check it yourself, which is the property that
matters for a study tool and the one an accuracy score hides. Every answer in the UI carries
the badge; hovering shows the per-citation verdict.

It is deliberately deterministic — regex plus set comparison, no model call, sub-millisecond.
A judge that asks another LLM "is this citation right?" inherits exactly the unreliability it
is meant to catch.
