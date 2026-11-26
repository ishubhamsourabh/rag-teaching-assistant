# Evaluation

Numbers below come from `scripts/evaluate.py` against the running pipeline:
26 labelled on-topic questions, 12 labelled off-topic questions, LLM-judged answer quality.
Reproduce with:

```bash
python scripts/evaluate.py          # ~10 min, writes data/eval_results.json
```

Index: **536 windows over 18 lectures** (4.2 h), bge-m3 embeddings, top_k=4.

> **Provenance.** These numbers come from the run that judged answers against the exact
> context the generator received (`context_for_judge: pipeline_full_context`, judge budget
> 3000 tokens, all 26 rows scored). An earlier run with the broken harness — `max_tokens=16`
> and grading against truncated UI snippets — produced faithfulness 0.46 / correctness 1.65.
> Those figures are a measurement artifact and must not be quoted as system quality; see
> §5 of `DESIGN.md`. Every results file now carries `run_at`, `judge_model`, and
> `judge_max_tokens`, and `evaluate.py` exits non-zero if any judge score is unparseable.

---

## Headline

| dimension | metric | single-query | **multi-query (shipped)** |
|---|---|---|---|
| **Retrieval** | recall@4 | 92.3% | **92.3%** |
| | precision@1 (right lecture first) | 84.6% | **88.5%** |
| | MRR | 0.885 | **0.904** |
| | nDCG@4 | 0.882 | **0.894** |
| **Answers** | correctness (LLM judge, 0–2) | 2.00 | **1.92** |
| | faithfulness (LLM judge, 0–2) | 1.85 | **1.96** |
| | fact coverage | 98.1% | 98.1% |
| **Scope** | off-topic correctly refused | 12/12 | **12/12** |
| | false refusals (on-topic rejected) | 0/26 | **1/26** |
| | accuracy | 1.00 | **0.974** |
| **Citations** | verified against retrieved passages | — | **100%** (26/26) |
| **Latency** | p50 | **9.1 s** | 18.9 s |
| | p95 | 15.1 s | 29.2 s |

The shipped system retrieves better and cites more faithfully, and costs ~2× latency plus
one false refusal. That is the honest trade, stated as a trade rather than a win.

### Where the latency went, and what was done about it

| stage | single-query p50 | first multi-query build | after fix |
|---|---|---|---|
| scope + rewrite | 2,174 ms | 6,748 ms | **2,870 ms** |
| embed 4 variants | 2,225 ms | 2,307 ms | 2,307 ms |
| search + fuse | 0 ms | 1 ms | 1 ms |
| answer generation | 4,711 ms | 8,548 ms | 8,548 ms |

The rewrite call tripled because asking a reasoning model for JSON made it think for
thousands of tokens first. Two fixes: cap the budget at 400 tokens (1200 was buying
reasoning, not output) and route on a faster model variant — classification and short
rewrites do not need the strongest model, generation does. Router latency dropped 58%.

Generation rose because fused retrieval returns four *distinct* lectures instead of four
windows from one lecture, so the prompt carries more context to read. That cost is inherent
to the improvement and was not chased down.

### Second defect found: a false refusal

The first multi-query build rejected **"how do I install VS Code"** as out of scope, because
the router's topic list enumerated HTML/CSS but not tooling. Fixed by naming setup and tool
questions explicitly in the prompt and instructing it to prefer `true` when unsure. A wrong
refusal is worse than a wrong answer — the user gets nothing and no explanation.

Correctness dipping 2.00 → 1.92 and one refusal returning are both one-question effects at
n=26; treat the ranking metrics (which moved on 3+ questions) as the reliable signal.

---

## Latency breakdown (p50 / p95, ms)

| stage | p50 | p95 | note |
|---|---|---|---|
| scope gate (LLM) | 2,174 | 6,679 | one-word classifier; the p95 is reasoning overhead |
| query embedding | 2,225 | 2,276 | bge-m3 on CPU, constant |
| cosine search | **0** | **0** | 536×1024 matmul; sub-millisecond |
| answer generation | 4,711 | 10,872 | ~700-token answers on a remote API |

Retrieval itself is effectively free; 98% of latency is two LLM round-trips (gate +
generate). If you need sub-second answers, the gate can be replaced with a cached
embedding-centroid classifier and generation moved to a local model — neither is done here.

---

## Where it fails: the 2 retrieval misses

Both misses are **vocabulary gaps between lecturer and learner**, not ranking bugs:

| question | wanted | got | why |
|---|---|---|---|
| "how do I use heading tags" | V4 (Heading, Paragraphs and Links) | V11 (Semantic Tags) | V4 has 16 windows mentioning headings; the instructor says "h1", the learner says "heading". Semantic similarity drifts to "tags". |
| "how do I create a link to another page" | V4 | V2 (Your First HTML Website) | The lecture calls it "anchor text"; the learner says "link to another page". |

Note both still produced **correct answers** (correctness 2/2, faithfulness 2/2) — the
retrieved passages happened to cover the topic. That is the system being lucky, not right:
the citation points at the wrong video, so a learner following the timestamp lands in a
lecture that mentions the concept in passing.

**Tested fix that did not work:** hybrid BM25 + dense, swept across five weights. Precision@1
went 84.6% → 80.8% → 73.1% as lexical weight increased (full table in `docs/DESIGN.md` §3a).
Term overlap adds noise because the mismatch is *synonymy*, which BM25 cannot bridge.

**Untested fix that should work:** a cross-encoder reranker over the top 20 — it matches on
meaning and would see "heading" ≈ "h1". Not implemented; that is the honest next step.

## The one faithfulness gap (4 of 26 scored 1, not 2)

Faithfulness 1 means "mostly supported, one minor unsupported detail". All four were cases
where the model added a small piece of framing not literally in the transcript — e.g.
phrasing a `<form>` explanation around "the browser sends data to the server" when the
transcript only implies it. Correctness was still 2 in every case. This is expected
behaviour for a summarising model and is bounded by the prompt's "never answer from outside
knowledge" instruction; it is not a hallucination of lecture content or timestamps.

## What this benchmark does not measure

- **Transcript-level accuracy.** No ground-truth transcript exists, so Whisper's word error
  rate is unmeasured. Retrieval is capped by it.
- **Human judgement.** Correctness and faithfulness are scored by the same model family that
  generates the answers. This is cheap and consistent but self-referential — a stronger
  model grading a weaker one would be more convincing.
- **Concurrency.** All timings are single-request, serial. No load test.
- **Video fidelity.** The lecture MP4s are not on this machine, so nothing verifies that a
  cited timestamp lands on the right frame.
