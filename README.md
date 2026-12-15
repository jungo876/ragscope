# ragscope: a RAG system that measures itself

![CI](https://github.com/jungo876/ragscope/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

Question answering over the **FastAPI documentation**, with cited answers. More importantly, every design choice in the pipeline is measured: chunking strategy, retriever, reranking, answer faithfulness and hallucination on out-of-scope questions.

**[Live demo](https://ragscope-tau.vercel.app)** (retrieval only) · **[Results](#results)** · **[How it's evaluated](#evaluation-methodology)** · **[Architecture](#architecture)** · **[Deploy](#deploy)**

**Headline:** across 16 chunking × retriever configurations on a 55-question golden set, small-to-big ("parent") chunking with hybrid search and a cross-encoder reranker gives the best ranking (**recall@5 0.88, MRR 0.77**) in **under 1 s on a CPU**.

![The built-in evaluation dashboard: recall@5 for all 16 configurations](docs/evaluation.png)

<details>
<summary>Search view: the top 3 sources for "How do I override a dependency in tests?" are the exact FastAPI section</summary>

![Retrieved, cited sections for a question](docs/retrieval.png)

</details>

## Why this project

Most RAG demos stop at "it answers questions." This one answers *how well, and which design choices made the difference*:

- **4 chunking strategies × 4 retrievers = 16 configurations**, each scored on a golden set of 65 questions
- Retrieval is scored **without an LLM**: a chunk counts as relevant only if it contains the gold evidence span, so the metrics are cheap, deterministic and comparable across chunkings
- Answers are scored by an **LLM judge** on two separate axes: correctness (vs a reference answer) and faithfulness (is every claim supported by the retrieved text?)
- **10 out-of-scope questions** measure whether the system says "the docs don't cover this" instead of hallucinating
- Shipped as a **deployable web app** (FastAPI + Docker) with the evaluation dashboard built in

## Results

<!-- RESULTS:START -->
### Retrieval: 4 chunking strategies × 4 retrievers (55 answerable questions, top-5)

| Chunking | Retriever | Recall@5 (95% CI) | Hit@1 | MRR | nDCG@5 | Context tokens | p50 latency (CPU) |
|---|---|---|---|---|---|---|---|
| semantic | hybrid + rerank | **0.927** (0.86–0.98) | 0.545 | 0.701 | 0.774 | 1264 | 2760 ms |
| **parent** | **hybrid + rerank** ⭐ | 0.882 (0.81–0.94) | **0.673** | **0.771** | **0.797** | 1398 | 813 ms |
| parent | hybrid | 0.846 (0.76–0.93) | 0.582 | 0.714 | 0.739 | 1448 | 24 ms |
| parent | dense | 0.846 (0.76–0.93) | 0.545 | 0.689 | 0.734 | 1554 | 11 ms |
| fixed | hybrid + rerank | 0.836 (0.74–0.93) | 0.600 | 0.732 | 0.756 | 1412 | 2339 ms |
| fixed | hybrid | 0.836 (0.74–0.92) | 0.509 | 0.649 | 0.700 | 1425 | 16 ms |
| structure | hybrid + rerank | 0.818 (0.73–0.91) | 0.582 | 0.698 | 0.719 | 1059 | 2501 ms |
| fixed | bm25 | 0.809 (0.71–0.90) | 0.473 | 0.634 | 0.676 | 1424 | 4 ms |
| structure | dense | 0.800 (0.71–0.88) | 0.564 | 0.685 | 0.707 | 1045 | 11 ms |
| parent | bm25 | 0.800 (0.70–0.89) | 0.509 | 0.636 | 0.669 | 1375 | 12 ms |
| structure | hybrid | 0.791 (0.69–0.89) | 0.545 | 0.665 | 0.689 | 1066 | 17 ms |
| fixed | dense | 0.791 (0.69–0.88) | 0.418 | 0.588 | 0.631 | 1412 | 12 ms |
| semantic | hybrid | 0.764 (0.66–0.86) | 0.473 | 0.628 | 0.658 | 1249 | 16 ms |
| semantic | bm25 | 0.764 (0.66–0.86) | 0.455 | 0.592 | 0.636 | 1157 | 4 ms |
| semantic | dense | 0.736 (0.63–0.84) | 0.364 | 0.555 | 0.591 | 1232 | 11 ms |
| structure | bm25 | 0.709 (0.60–0.82) | 0.455 | 0.585 | 0.610 | 1020 | 5 ms |

Full output: [results/retrieval/latest.md](results/retrieval/latest.md) and per-question JSON. The experiment is deterministic: rerunning `ragscope eval-retrieval` from a clean checkout reproduces every metric above exactly (checked 2026-12-13). Latency varies with the machine.

**What the numbers say**
1. **Reranking improved ranking (MRR) for all four chunking strategies**, and recall for three of them (fixed stayed at 0.836). The largest jump was semantic chunks, from 0.76 to 0.93 recall@5: hybrid search finds the right passage somewhere in its top 30, and the cross-encoder pulls it into the top 5.
2. **Small-to-big ("parent") chunking ranks best.** Matching on small child chunks and returning the whole parent section gives the best Hit@1, MRR and nDCG. Reranking is also 3× faster, because the cross-encoder scores short child chunks instead of 1,200-character windows.
3. **Hybrid fusion alone is not a clear win.** It beats both single retrievers only for fixed chunks, ties the better one for parent and semantic, and trails dense for structure chunks. Its value shows up as a candidate generator for the reranker: hybrid+rerank is the best retriever for every chunking.
4. **Highest recall isn't automatically the best choice.** Semantic+rerank has the top recall, but its first result is right only 55% of the time (vs 67%) and it costs 2.8 s per query on CPU. Its confidence interval overlaps parent+rerank's, so the extra recall isn't statistically clear.
5. **Context budgets are comparable** (1,000–1,550 tokens for the top 5), so no configuration wins just by sending more text.

**Default chosen for the app: `parent` + `hybrid_rerank`**: the best ranking quality, recall within noise of the top, and under 1 s on a free CPU host.

### Answer quality (LLM judge)
_Results pending: `ragscope eval-e2e` scores correctness, faithfulness, citation precision, abstention on the 10 out-of-scope questions, and latency and cost per answer. The judge, metrics and runner are in [ragscope/eval/](ragscope/eval/)._
<!-- RESULTS:END -->

## Architecture

```
                 ┌──────────── offline (build time) ────────────┐
 FastAPI docs ──►│ ingest: resolve code includes, strip mkdocs   │
 (mkdocs md)     │ syntax, keep section anchors for citations    │
                 │        │                                      │
                 │ chunk: fixed | structure | semantic | parent  │
                 │        │                                      │
                 │ embed (bge-small, ONNX) + BM25 index          │
                 └────────┼──────────────────────────────────────┘
                          ▼
 question ──► BM25 ─┐
                    ├─ RRF fusion ─► cross-encoder rerank ─► top-5 sections
 question ──► dense ┘                                          │
                                                               ▼
                                      Claude: answer from excerpts only,
                                      structured output {answerable, answer, citations}
                                                               │
                                      UI: answer with [n] links to section URLs
```

| Stage | Choice | Why |
|---|---|---|
| Ingestion | Custom mkdocs cleaner | The docs pull code from separate files (`{* docs_src/... *}`). Without resolving those, every code example is missing from the index |
| Chunking | `parent` (small-to-big): index ~400-char children, return the whole heading-delimited section, code blocks kept whole | Best ranking quality in the experiment; sections are citable by URL |
| Lexical | BM25, code-aware tokenizer (`response_model` → `response_model`, `response`, `model`) | Exact API names matter in technical docs |
| Dense | `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU) | Small enough for a free CPU host; no PyTorch in the image |
| Fusion | Reciprocal Rank Fusion (k=60) | Rank-based, so BM25 and cosine scores never need calibrating |
| Rerank | `ms-marco-MiniLM-L-6-v2` cross-encoder on the top 30 | Reads query and passage together, so it judges relevance better than embedding similarity |
| Vector store | numpy matrix (~1 ms/query) | Right-sized for ~1.5k chunks; swap for FAISS or a vector DB past ~1M |
| Generation | Claude, structured output, low effort | Guaranteed-parseable citations; an explicit `answerable` flag for abstention |

## Evaluation methodology

**Golden set** ([data/eval/golden.yaml](data/eval/golden.yaml)): 55 answerable questions (factual, how-to, conceptual, multi-hop) plus 10 out-of-scope ones. Questions are written the way users ask, not copied from the docs, so lexical overlap alone doesn't solve them. Each answerable question has a reference answer and **verbatim evidence spans**; a test ([tests/test_eval.py](tests/test_eval.py)) checks that every span exists in the corpus.

**Retrieval metrics** (no LLM, deterministic):
- *Recall@k*: share of a question's evidence spans found in the top k
- *Hit@1*, *MRR*, *nDCG@5*: how high the first relevant result ranks
- *Context tokens*: how much text the top 5 results send to the LLM. Bigger chunks can raise recall just by sending more text, so recall is always reported next to this cost

A chunk is relevant if it contains ≥80% of an evidence span's tokens, in order. That makes the same golden set work for any chunking strategy.

**Answer metrics** (`ragscope eval-e2e`, LLM judge):
- *Correctness*: judge compares the answer with the reference (1–5, rescaled to 0–1)
- *Faithfulness*: judge splits the answer into atomic claims and checks each against the retrieved excerpts only. This catches hallucination even when the answer happens to be right
- *Citation precision*: share of cited excerpts that actually contain gold evidence (computed, not judged)
- *Abstention accuracy*: on out-of-scope questions, how often the system says it doesn't know
- *False abstention*: on answerable questions, how often it wrongly refuses
- Latency p50/p95 and cost per question

**Growing the set:** `ragscope gen-qa -n 100` drafts synthetic questions from random chunks, keeps only those whose evidence quote really appears in the chunk, and writes them to a review file. They are never merged automatically.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                                 # offline, no API key, no model downloads

ragscope eval-retrieval                                # 16-config retrieval matrix (offline)
export ANTHROPIC_API_KEY=sk-ant-...                    # PowerShell: $env:ANTHROPIC_API_KEY="..."
ragscope ask "How do I override a dependency in tests?"
ragscope eval-e2e --limit 20                           # answers + LLM judge on a subset
ragscope serve                                         # http://127.0.0.1:8000
```

The cleaned corpus and prebuilt indexes are committed, so nothing needs rebuilding. To rebuild from source:
```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/fastapi/fastapi _fastapi_src
git -C _fastapi_src sparse-checkout set docs/en/docs docs_src
ragscope ingest --src _fastapi_src/docs/en/docs
ragscope build-index
```

## Deploy

The Docker image bakes in the models and indexes, so the container starts fast and never downloads at runtime. It listens on `$PORT` (default 7860).

**Hugging Face Spaces (free):** create a Space with the **Docker** SDK and push this repo to it. Add this front matter at the top of the Space's README:
```yaml
---
title: ragscope
sdk: docker
app_port: 7860
---
```
Then add `ANTHROPIC_API_KEY` under *Settings → Variables and secrets*.

**Render:** *New → Blueprint* → select the repo (uses [render.yaml](render.yaml)), then set `ANTHROPIC_API_KEY`.

**Vercel (what the [live demo](https://ragscope-tau.vercel.app) runs on):** [deploy/vercel/build.py](deploy/vercel/build.py) assembles a self-contained bundle (code, the default index, ONNX models), so a cold start downloads nothing:
```bash
python deploy/vercel/build.py ../ragscope-bundle
cd ../ragscope-bundle && vercel deploy --prod
```
The demo has no LLM key, so it runs retrieval only. Reranked searches take 2-3 s on its shared CPU, slower than the laptop numbers above. Rate-limit state is per process, so with several serverless instances the limits are approximate; exact limits would need a shared store such as Redis.

**Anywhere with Docker:**
```bash
docker build -t ragscope .
docker run -p 7860:7860 -e ANTHROPIC_API_KEY=sk-ant-... ragscope
```

### Production hardening

A public demo spends two things: **CPU** (a reranked search runs a cross-encoder for 1-3 s) and **money** (each answer is an LLM call). [ragscope/ops.py](ragscope/ops.py) guards both:

| Guard | Protects | Default | Over the limit |
|---|---|---|---|
| Compute token bucket per client, on `/api/search` and `/api/ask`, checked **before** any work | CPU | 30/min, burst 10 | `429` + `Retry-After` |
| Concurrent retrievals | thread pool / CPU | 4 | fast `503` + `Retry-After`, no pile-up |
| Answer limit per client | API credits | 6/min | `429`, retrieval results still returned |
| Global daily answer cap (UTC) | API credits | 300/day | `429`, retrieval results still returned |

**Client identity can't be spoofed.** `X-Forwarded-For` is ignored unless `RAGSCOPE_TRUSTED_PROXY_HOPS` is set, and then it is read **from the right**: each proxy appends the address it saw, so with N trusted proxies the client is the N-th entry from the end, and anything to its left is client-controlled. (An earlier version trusted the leftmost entry, so rotating the header gave a fresh rate-limit bucket on every request; a test now covers this.) uvicorn runs without `--proxy-headers` for the same reason.

**Observability:** every response carries an `X-Request-ID` (a safe incoming one is reused, anything else is replaced, which blocks header/log injection), each request writes one JSON access-log line, and `/metrics` exposes Prometheus counters and histograms (requests and latency per **route template**, answer outcomes, refusals by reason, retrievals in flight, LLM spend in USD), optionally behind `RAGSCOPE_METRICS_TOKEN`. `/api/live` is liveness (Docker `HEALTHCHECK`), `/api/health` is readiness (indexes loaded; Render's deploy gate).

**Security headers:** strict CSP on the app (scripts only from the app itself, `frame-ancestors 'none'`), a separate policy for `/docs`, `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`; the image runs as a non-root user and sends no `Server` header. CI builds the image and checks the headers, `/api/live` and `/metrics` against the running container.

To lower cost per answer, set `RAGSCOPE_GENERATION_MODEL` to a smaller model. Without an API key the app runs in retrieval-only mode.

## API

| Endpoint | Description |
|---|---|
| `POST /api/ask` | `{question, retriever?, top_k?}` → cited answer, sources, timings, cost |
| `POST /api/search` | Retrieval only, any `chunking` × `retriever`. No LLM call |
| `GET /api/eval/retrieval` | Latest retrieval matrix |
| `GET /api/eval/e2e` | Latest answer-quality summary |
| `GET /api/health` | Loaded indexes, whether generation is enabled |
| `GET /api/live` | Liveness |
| `GET /metrics` | Prometheus metrics (bearer token if `RAGSCOPE_METRICS_TOKEN` is set) |
| `GET /docs` | Interactive OpenAPI docs |

## Project layout

```
ragscope/
  ingest.py        mkdocs markdown -> clean documents (+ code includes, section URLs)
  chunking.py      fixed | structure | semantic | parent (small-to-big)
  retrieval.py     BM25, dense, RRF hybrid, cross-encoder rerank, parent collapsing
  store.py         build / save / load an index per chunking strategy
  generation.py    prompt + structured CitedAnswer schema
  pipeline.py      retrieve -> generate, with timings and cost
  api.py           FastAPI service, serves the UI
  ops.py           rate limits, concurrency cap, request IDs, metrics, security headers
  static/          web UI (vanilla JS, no build step)
  eval/
    dataset.py     golden set + evidence matching
    metrics.py     recall@k, hit@k, MRR, nDCG
    retrieval_eval.py  the 16-config experiment
    judge.py       LLM-as-judge (correctness, claim-level faithfulness)
    e2e_eval.py    end-to-end answer evaluation
    synth.py       synthetic question drafting with evidence verification
data/corpus/       cleaned FastAPI docs (MIT license, © Sebastián Ramírez)
data/eval/         golden.yaml
data/index/        prebuilt indexes
results/           experiment outputs (JSON + markdown)
tests/             offline tests: fake embedder + fake LLM
```

## Limitations and next steps
- The golden set is 65 hand-written questions. That's enough to rank configurations, but small differences (±0.02) are within noise. Grow it with `gen-qa` and human review
- The LLM judge is itself a model; spot-check its rationales (saved per question in `results/e2e/`)
- Next: query rewriting / HyDE, contextual chunk headers on vs off, a larger reranker (`bge-reranker-base`), and caching repeated questions

## License
Code: [MIT](LICENSE). Corpus: the [FastAPI documentation](https://github.com/fastapi/fastapi), MIT license, © Sebastián Ramírez ([notice](data/corpus/LICENSE-fastapi-docs)).
