"""HTTP API + web UI.

  GET  /                    the web UI (ask questions, browse eval results)
  POST /api/ask             retrieve + generate a cited answer
  POST /api/search          retrieval only (no LLM call), any chunking x retriever
  GET  /api/eval/retrieval  latest retrieval experiment results
  GET  /api/eval/e2e        latest end-to-end eval summary
  GET  /api/health          readiness + what's loaded
  GET  /api/live            liveness
  GET  /metrics             Prometheus metrics

Run locally:  uvicorn ragscope.api:app --reload
"""

from __future__ import annotations

import hmac
import json
import logging
import math
import os
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chunking import STRATEGIES
from .config import settings
from .ops import Guards, client_ip, log_access, new_request_id, request_id_var, security_headers
from .retrieval import RETRIEVERS

log = logging.getLogger("ragscope")
STATIC_DIR = Path(__file__).parent / "static"


# --------------------------------------------------------------- guards ---

def _client(request: Request) -> str:
    return client_ip(request.client.host if request.client else None,
                     request.headers.get("x-forwarded-for"), State.guards.trusted_hops)


def _too_many(reason: str, message: str, retry_after: float, status: int = 429) -> HTTPException:
    State.guards.metrics.rejected.labels(reason).inc()
    return HTTPException(status, message, headers={"Retry-After": str(max(1, math.ceil(retry_after)))})


@contextmanager
def _compute_slot(request: Request):
    """Per-client compute limit, then a free retrieval slot, before any CPU is spent."""
    g = State.guards
    if (wait := g.compute.take(_client(request))) is not None:
        raise _too_many("compute_rate", "Too many requests. Please slow down.", wait)
    if not g.slots.acquire():
        raise _too_many("busy", "The server is busy. Please retry in a few seconds.", 3, status=503)
    g.metrics.in_flight.set(g.slots.in_use)
    try:
        yield
    finally:
        g.slots.release()
        g.metrics.in_flight.set(g.slots.in_use)


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


# ------------------------------------------------------------------ app ---

class State:
    kbs: dict = {}
    pipeline = None
    guards: Guards | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    from .embeddings import get_embedder, get_reranker
    from .pipeline import RAGPipeline
    from .store import KnowledgeBase

    if not State.kbs:  # tests pre-populate State with fakes
        embedder = get_embedder()
        for strategy in STRATEGIES:
            try:
                State.kbs[strategy] = KnowledgeBase.load(strategy, embedder)
            except FileNotFoundError:
                log.warning("index for %s not found; skipping", strategy)
        if settings.chunking not in State.kbs:
            State.kbs[settings.chunking] = KnowledgeBase.load_or_build(settings.chunking, embedder)
        if "rerank" in settings.retriever:
            get_reranker()  # load now so the first request isn't slow
    if State.pipeline is None:
        State.pipeline = RAGPipeline(State.kbs[settings.chunking])
    State.guards = Guards(settings)
    log.info("loaded indexes: %s", list(State.kbs))
    yield


app = FastAPI(title="ragscope", version="0.1.0", lifespan=lifespan,
              description="RAG over the FastAPI docs, with built-in retrieval and answer-quality evaluation.")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Request ID, security headers, JSON access log and per-route metrics."""
    rid = new_request_id(request.headers.get("x-request-id"))
    token = request_id_var.set(rid)
    t0 = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = rid
        for k, v in security_headers(request.url.path).items():
            response.headers.setdefault(k, v)
        return response
    finally:
        dt = time.perf_counter() - t0
        route = getattr(request.scope.get("route"), "path", None)
        if route is None:  # mounted static files have no route template
            route = "/static" if request.url.path.startswith("/static/") else "unmatched"
        if State.guards is not None:
            State.guards.metrics.requests.labels(request.method, route, str(status)).inc()
            State.guards.metrics.latency.labels(route).observe(dt)
        log_access(request.method, route, status, dt * 1000, request.client.host if request.client else "-")
        request_id_var.reset(token)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    retriever: str | None = Field(default=None, description=f"one of {RETRIEVERS}")
    top_k: int | None = Field(default=None, ge=1, le=10)


class SearchRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    chunking: str | None = None
    retriever: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


def _kb(chunking: str | None):
    name = chunking or settings.chunking
    if name not in State.kbs:
        raise HTTPException(400, f"chunking '{name}' not available; loaded: {sorted(State.kbs)}")
    return State.kbs[name]


def _retriever_name(name: str | None) -> str:
    name = name or settings.retriever
    if name not in RETRIEVERS:
        raise HTTPException(400, f"retriever must be one of {RETRIEVERS}")
    return name


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/live")
def live():
    """Liveness: the process answers. Readiness and what is loaded: /api/health."""
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def metrics(request: Request):
    if settings.metrics_token:
        given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(given, settings.metrics_token):
            raise HTTPException(401, "metrics token required")
    return Response(generate_latest(State.guards.metrics.registry), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/health")
def health():
    return {"status": "ok", "indexes": {k: len(v.chunks) for k, v in State.kbs.items()},
            "llm_enabled": llm_available(), "defaults": State.pipeline.config if State.pipeline else None,
            "retrievers": RETRIEVERS}


@app.post("/api/ask")
def ask(req: AskRequest, request: Request):
    from .pipeline import RAGPipeline

    pipe = State.pipeline
    retriever = _retriever_name(req.retriever) if req.retriever else pipe.retriever_name
    if retriever != pipe.retriever_name or (req.top_k and req.top_k != pipe.top_k):
        pipe = RAGPipeline(pipe.kb, retriever=retriever, top_k=req.top_k or pipe.top_k,
                           model=pipe.model, effort=pipe.effort, llm_call=pipe.llm_call)

    g = State.guards
    with _compute_slot(request):
        if not llm_available():
            resp = pipe.ask(req.question, generate=False)
            resp.error = "Retrieval-only demo: the sources below were searched and reranked live. Written answers are turned off here."
            g.metrics.answers.labels("retrieval_only").inc()
            return resp.to_dict()
        # Over the answer limits, still return the (already paid for) retrieval results.
        refused = None
        if (wait := g.answers.take(_client(request))) is not None:
            refused = ("answer_rate", f"Answer limit reached. Try again in {math.ceil(wait)} s; sources shown below.")
        elif not g.daily.take():
            refused = ("daily_cap", "The demo's daily answer budget is used up. Retrieval-only search still works.")
        if refused:
            g.metrics.rejected.labels(refused[0]).inc()
            resp = pipe.ask(req.question, generate=False)
            resp.error = refused[1]
            return JSONResponse(resp.to_dict(), status_code=429)

        resp = pipe.ask(req.question)
    if resp.error:
        log.error("generation failed: %s", resp.error)
        resp.error = "Answer generation failed. The retrieved sources are shown below."
        g.metrics.answers.labels("error").inc()
    else:
        g.metrics.answers.labels("answered" if resp.answerable else "abstained").inc()
        g.metrics.llm_cost.inc(float(resp.usage.get("cost_usd") or 0.0))
    return resp.to_dict()


@app.post("/api/search")
def search(req: SearchRequest, request: Request):
    kb = _kb(req.chunking)
    retriever = kb.retriever(_retriever_name(req.retriever))
    with _compute_slot(request):
        t0 = time.perf_counter()
        hits = retriever.search(req.question, req.top_k)
        ms = (time.perf_counter() - t0) * 1000
    return {"question": req.question, "chunking": kb.strategy, "retriever": retriever.name,
            "latency_ms": round(ms, 1),
            "hits": [{"rank": h.rank, "score": round(h.score, 4), "title": h.chunk.breadcrumb,
                      "url": h.chunk.url, "text": h.chunk.text} for h in hits]}


def _read_json(path: Path):
    if not path.exists():
        raise HTTPException(404, "no results yet: run the evaluation first")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/eval/retrieval")
def eval_retrieval():
    data = _read_json(settings.results_dir / "retrieval" / "latest.json")
    for c in data["configs"]:
        c.pop("per_question", None)
    return data


@app.get("/api/eval/e2e")
def eval_e2e():
    data = _read_json(settings.results_dir / "e2e" / "latest.json")
    data["rows"] = [{k: r.get(k) for k in ("id", "type", "question", "correctness", "faithfulness",
                                          "abstained", "citation_precision", "latency_ms")} for r in data["rows"]]
    return data
