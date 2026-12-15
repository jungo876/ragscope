"""Retrieval experiments: every chunking strategy x every retriever, scored on the
golden set. Runs fully offline (local models), so no API key is needed.

Reports quality (recall@k, hit@k, MRR, nDCG) next to cost (context tokens sent to
the LLM, latency), because a bigger chunk can raise recall just by sending more text.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..chunking import STRATEGIES
from ..config import settings
from ..retrieval import RETRIEVERS
from .dataset import QAItem, load_golden, matched_evidence
from .metrics import hit_at_k, mrr, ndcg_at_k, percentile, recall_at_k

KS = (1, 3, 5, 10)


@dataclass
class ConfigResult:
    chunking: str
    retriever: str
    n_chunks: int
    metrics: dict
    by_type: dict
    per_question: list[dict]

    @property
    def name(self) -> str:
        return f"{self.chunking}+{self.retriever}"


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval of the mean, resampling questions.
    With ~55 questions this is wide, which is the honest answer to "is A better than B?"."""
    import numpy as np

    if not values:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = rng.choice(arr, size=(n, len(arr)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate_config(kb, retriever_name: str, items: list[QAItem], top_k: int = 5) -> ConfigResult:
    retriever = kb.retriever(retriever_name)
    answerable = [i for i in items if i.answerable]
    rows, latencies = [], []
    max_k = max(KS)
    retriever.search("warm up", 3)  # load models / caches before timing

    for item in answerable:
        t0 = time.perf_counter()
        hits = retriever.search(item.question, max_k)
        latencies.append((time.perf_counter() - t0) * 1000)
        matches = [matched_evidence(item, h.chunk.text) for h in hits]
        n_ev = len(item.evidence)
        row = {
            "id": item.id, "type": item.type,
            **{f"recall@{k}": recall_at_k(matches, n_ev, k) for k in KS},
            **{f"hit@{k}": hit_at_k(matches, k) for k in KS},
            "mrr": mrr(matches), f"ndcg@{top_k}": ndcg_at_k(matches, n_ev, top_k),
            "context_tokens": sum(h.chunk.n_tokens for h in hits[:top_k]),
            "top_docs": [h.chunk.doc_id for h in hits[:top_k]],
        }
        rows.append(row)

    def agg(rs: list[dict]) -> dict:
        keys = [k for k in rs[0] if isinstance(rs[0][k], (int, float))] if rs else []
        return {k: round(statistics.mean(r[k] for r in rs), 4) for k in keys}

    metrics = agg(rows)
    lo, hi = bootstrap_ci([r[f"recall@{top_k}"] for r in rows])
    metrics[f"recall@{top_k}_ci95"] = [round(lo, 3), round(hi, 3)]
    metrics["latency_p50_ms"] = round(percentile(latencies, 50), 1)
    metrics["latency_p95_ms"] = round(percentile(latencies, 95), 1)
    by_type = {t: agg([r for r in rows if r["type"] == t]) for t in sorted({r["type"] for r in rows})}
    return ConfigResult(kb.strategy, retriever_name, len(kb.chunks), metrics, by_type, rows)


def run_matrix(strategies=STRATEGIES, retrievers=RETRIEVERS, golden: Path | None = None,
               top_k: int = 5, out_dir: Path | None = None, log=print) -> list[ConfigResult]:
    from ..embeddings import get_embedder
    from ..store import KnowledgeBase

    items = load_golden(golden or settings.golden_path)
    embedder = get_embedder()
    results = []
    for strategy in strategies:
        kb = KnowledgeBase.load_or_build(strategy, embedder)
        for r in retrievers:
            res = evaluate_config(kb, r, items, top_k)
            m = res.metrics
            log(f"{res.name:<28} recall@{top_k}={m[f'recall@{top_k}']:.3f}  mrr={m['mrr']:.3f}  "
                f"ctx_tokens={m['context_tokens']:.0f}  p50={m['latency_p50_ms']}ms")
            results.append(res)

    out_dir = Path(out_dir or settings.results_dir / "retrieval")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "golden_set": Path(golden or settings.golden_path).name, "top_k": top_k,
        "n_questions": sum(i.answerable for i in items),
        "embedding_model": settings.embedding_model, "reranker_model": settings.reranker_model,
        "configs": [{"chunking": r.chunking, "retriever": r.retriever, "n_chunks": r.n_chunks,
                     "metrics": r.metrics, "by_type": r.by_type, "per_question": r.per_question}
                    for r in results],
    }
    (out_dir / "latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "latest.md").write_text(render_markdown(results, top_k), encoding="utf-8")
    return results


def render_markdown(results: list[ConfigResult], top_k: int = 5) -> str:
    lines = [
        f"| Chunking | Retriever | Recall@{top_k} (95% CI) | Hit@1 | MRR | nDCG@{top_k} | Context tokens | p50 latency |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: (-r.metrics[f"recall@{top_k}"], -r.metrics["mrr"])):
        m = r.metrics
        lo, hi = m.get(f"recall@{top_k}_ci95", [0, 0])
        lines.append(
            f"| {r.chunking} | {r.retriever} | {m[f'recall@{top_k}']:.3f} ({lo:.2f}–{hi:.2f}) | "
            f"{m['hit@1']:.3f} | {m['mrr']:.3f} | {m[f'ndcg@{top_k}']:.3f} | {m['context_tokens']:.0f} | "
            f"{m['latency_p50_ms']:.0f} ms |")
    return "\n".join(lines) + "\n"
