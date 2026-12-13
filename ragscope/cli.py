"""ragscope command line.

  ragscope ingest --src path/to/fastapi/docs/en/docs   clean the raw docs into data/corpus
  ragscope build-index                                  chunk + embed with every strategy
  ragscope eval-retrieval                               chunking x retriever matrix (offline)
  ragscope eval-e2e --limit 20                          answers + LLM judge (needs API key)
  ragscope ask "How do I add CORS?"                     one question from the terminal
  ragscope gen-qa -n 50                                 draft synthetic questions for review
  ragscope serve                                        web UI + API on :8000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .chunking import STRATEGIES
from .config import settings
from .retrieval import RETRIEVERS


def cmd_ingest(a):
    from .ingest import load_docs, write_jsonl
    docs = load_docs(Path(a.src))
    write_jsonl(docs, settings.corpus_path)
    print(f"{len(docs)} documents, {sum(len(d.text.split()) for d in docs):,} words -> {settings.corpus_path}")


def cmd_build_index(a):
    import time
    from .embeddings import get_embedder
    from .store import KnowledgeBase
    emb = get_embedder()
    for s in a.strategies:
        t0 = time.time()
        kb = KnowledgeBase.build(s, emb)
        path = kb.save()
        print(f"{s:<10} {len(kb.chunks):>5} chunks  {time.time() - t0:6.1f}s  -> {path}")


def cmd_eval_retrieval(a):
    from .eval.retrieval_eval import render_markdown, run_matrix
    results = run_matrix(a.strategies, a.retrievers, top_k=a.top_k)
    print("\n" + render_markdown(results, a.top_k))
    print(f"saved: {settings.results_dir / 'retrieval' / 'latest.json'}")


def _pipeline(a):
    from .embeddings import get_embedder
    from .pipeline import RAGPipeline
    from .store import KnowledgeBase
    kb = KnowledgeBase.load_or_build(a.chunking, get_embedder())
    return RAGPipeline(kb, retriever=a.retriever, top_k=a.top_k, model=a.model)


def cmd_eval_e2e(a):
    from .eval.e2e_eval import run_e2e
    payload = run_e2e(_pipeline(a), limit=a.limit, workers=a.workers)
    print(json.dumps(payload["summary"], indent=2))


def cmd_ask(a):
    resp = _pipeline(a).ask(a.question, generate=not a.no_llm)
    if resp.error:
        print(f"[!] {resp.error}", file=sys.stderr)
    if resp.answer:
        print(resp.answer, "\n")
    for s in resp.sources:
        mark = "*" if s.id in resp.citations else " "
        print(f"{mark}[{s.id}] {s.title}\n     {s.url}")
    print(f"\n{resp.timings_ms}  {resp.usage.get('cost_usd', '')}")


def cmd_gen_qa(a):
    from .eval.synth import generate
    out = generate(a.n)
    print(f"wrote candidates to {out}. Review them, then copy the good ones into {settings.golden_path}")


def cmd_serve(a):
    import uvicorn
    uvicorn.run("ragscope.api:app", host=a.host, port=a.port, reload=a.reload)


def main(argv=None):
    p = argparse.ArgumentParser(prog="ragscope", description="RAG over the FastAPI docs that measures itself.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest"); s.add_argument("--src", required=True); s.set_defaults(f=cmd_ingest)

    s = sub.add_parser("build-index")
    s.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    s.set_defaults(f=cmd_build_index)

    s = sub.add_parser("eval-retrieval")
    s.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    s.add_argument("--retrievers", nargs="+", default=list(RETRIEVERS), choices=RETRIEVERS)
    s.add_argument("--top-k", type=int, default=5)
    s.set_defaults(f=cmd_eval_retrieval)

    for name, fn in (("eval-e2e", cmd_eval_e2e), ("ask", cmd_ask)):
        s = sub.add_parser(name)
        if name == "ask":
            s.add_argument("question")
            s.add_argument("--no-llm", action="store_true", help="retrieval only")
        else:
            s.add_argument("--limit", type=int, help="evaluate only the first N answerable questions (+N/5 out-of-scope)")
            s.add_argument("--workers", type=int, default=4)
        s.add_argument("--chunking", default=settings.chunking, choices=STRATEGIES)
        s.add_argument("--retriever", default=settings.retriever, choices=RETRIEVERS)
        s.add_argument("--top-k", type=int, default=settings.top_k)
        s.add_argument("--model", default=settings.generation_model)
        s.set_defaults(f=fn)

    s = sub.add_parser("gen-qa"); s.add_argument("-n", type=int, default=50); s.set_defaults(f=cmd_gen_qa)

    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true"); s.set_defaults(f=cmd_serve)

    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
