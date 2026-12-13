"""HTTP API + web UI.

  GET  /                    the web UI (ask questions, browse eval results)
  POST /api/ask             retrieve + generate a cited answer
  POST /api/search          retrieval only (no LLM call), any chunking x retriever
  GET  /api/eval/retrieval  latest retrieval experiment results
  GET  /api/eval/e2e        latest end-to-end eval summary
  GET  /api/health          liveness + what's loaded

Run locally:  uvicorn ragscope.api:app --reload
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chunking import STRATEGIES
from .config import settings
from .retrieval import RETRIEVERS

log = logging.getLogger("ragscope")
STATIC_DIR = Path(__file__).parent / "static"


# ------------------------------------------------------------ rate limit ---

class RateLimiter:
    """Sliding-window limit per client IP, plus a global daily cap on LLM answers.
    In-memory: fine for a single-instance demo; use Redis for multiple replicas."""

    def __init__(self, per_minute: int, daily_cap: int):
        self.per_minute, self.daily_cap = per_minute, daily_cap
        self.windows: dict[str, deque] = defaultdict(deque)
        self.day, self.day_count = date.today(), 0
        self.lock = threading.Lock()

    def check(self, client: str) -> str | None:
        """Returns an error message if the request should be rejected."""
        now = time.monotonic()
        with self.lock:
            if date.today() != self.day:
                self.day, self.day_count = date.today(), 0
            if self.day_count >= self.daily_cap:
                return "The demo's daily answer budget is used up. Retrieval-only search still works."
            w = self.windows[client]
            while w and now - w[0] > 60:
                w.popleft()
            if len(w) >= self.per_minute:
                return f"Rate limit: {self.per_minute} answers per minute. Try again shortly."
            w.append(now)
            self.day_count += 1
            return None


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


# ------------------------------------------------------------------ app ---

class State:
    kbs: dict = {}
    pipeline = None
    limiter: RateLimiter | None = None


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
    State.limiter = RateLimiter(settings.rate_limit_per_minute, settings.daily_answer_cap)
    log.info("loaded indexes: %s", list(State.kbs))
    yield


app = FastAPI(title="ragscope", version="0.1.0", lifespan=lifespan,
              description="RAG over the FastAPI docs, with built-in retrieval and answer-quality evaluation.")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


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

    if not llm_available():
        resp = pipe.ask(req.question, generate=False)
        resp.error = "Answer generation is disabled on this deployment (no API key). Showing retrieved sources."
        return resp.to_dict()
    if msg := State.limiter.check(client_ip(request)):
        resp = pipe.ask(req.question, generate=False)
        resp.error = msg
        return JSONResponse(resp.to_dict(), status_code=429)

    resp = pipe.ask(req.question)
    if resp.error:
        log.error("generation failed: %s", resp.error)
        resp.error = "Answer generation failed. The retrieved sources are shown below."
    return resp.to_dict()


@app.post("/api/search")
def search(req: SearchRequest):
    kb = _kb(req.chunking)
    retriever = kb.retriever(_retriever_name(req.retriever))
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
