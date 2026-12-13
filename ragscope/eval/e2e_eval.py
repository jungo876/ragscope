"""End-to-end evaluation: retrieve -> generate -> judge, on the whole golden set.

Metrics
  correctness           judge score vs the reference answer, rescaled 1-5 -> 0-1
  faithfulness          share of the answer's claims supported by the retrieved excerpts
  citation_precision    share of cited excerpts that actually contain gold evidence (no LLM needed)
  abstention_accuracy   on out-of-scope questions: share where the system said it doesn't know
  false_abstention      on answerable questions: share where it wrongly said it doesn't know
  latency / cost        per question, generation + retrieval
"""

from __future__ import annotations

import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from ..config import settings
from ..pipeline import RAGPipeline
from .dataset import QAItem, load_golden, matched_evidence
from .judge import faithfulness, judge
from .metrics import percentile


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def evaluate_item(pipe: RAGPipeline, item: QAItem, judge_fn=judge) -> dict:
    resp = pipe.ask(item.question)
    row = {"id": item.id, "type": item.type, "question": item.question, "answer": resp.answer,
           "answerable_pred": resp.answerable, "citations": resp.citations, "error": resp.error,
           "latency_ms": resp.timings_ms.get("total"), "cost_usd": resp.usage.get("cost_usd", 0.0)}
    if resp.error:
        return row

    hits = resp.hits
    if item.answerable and resp.citations:
        good = [cid for cid in resp.citations if matched_evidence(item, resp.sources[cid - 1].text)]
        row["citation_precision"] = len(good) / len(resp.citations)

    try:
        j = judge_fn(item.question, item.answer, resp.answer or "", hits)
    except Exception as e:  # noqa: BLE001
        row["judge_error"] = f"{type(e).__name__}: {e}"
        return row
    jd = j.parsed
    abstained = jd.abstained or resp.answerable is False
    row.update({
        "correctness": (jd.correctness - 1) / 4 if item.answerable else None,
        "faithfulness": faithfulness(jd),
        "abstained": abstained,
        "judge_rationale": jd.rationale,
        "judge_cost_usd": j.cost_usd,
    })
    return row


def summarize(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["type"] != "unanswerable" and not r.get("error")]
    out_of_scope = [r for r in rows if r["type"] == "unanswerable" and not r.get("error")]
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms")]
    return {
        "n": len(rows),
        "errors": sum(1 for r in rows if r.get("error") or r.get("judge_error")),
        "correctness": _mean(r.get("correctness") for r in ans),
        "faithfulness": _mean(r.get("faithfulness") for r in rows if not r.get("error")),
        "citation_precision": _mean(r.get("citation_precision") for r in ans),
        "abstention_accuracy": _mean(float(r["abstained"]) for r in out_of_scope if "abstained" in r),
        "false_abstention": _mean(float(r["abstained"]) for r in ans if "abstained" in r),
        "latency_p50_ms": round(percentile(lat, 50)) if lat else None,
        "latency_p95_ms": round(percentile(lat, 95)) if lat else None,
        "cost_per_question_usd": _mean(r.get("cost_usd") for r in rows),
        "judge_cost_total_usd": round(sum(r.get("judge_cost_usd") or 0 for r in rows), 4),
    }


def run_e2e(pipe: RAGPipeline, golden: Path | None = None, limit: int | None = None,
            workers: int = 4, out_dir: Path | None = None, log=print) -> dict:
    items = load_golden(golden or settings.golden_path)
    if limit:
        answerable = [i for i in items if i.answerable][:limit]
        unanswerable = [i for i in items if not i.answerable][: max(1, limit // 5)]
        items = answerable + unanswerable

    def work(item):
        row = evaluate_item(pipe, item)
        flag = "ERR" if row.get("error") or row.get("judge_error") else \
            f"corr={row.get('correctness')} faith={row.get('faithfulness')}"
        log(f"  {item.id} {flag}")
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(work, items))

    summary = summarize(rows)
    payload = {"created": datetime.now().isoformat(timespec="seconds"), "config": pipe.config,
               "judge_model": settings.judge_model, "summary": summary, "rows": rows}
    out_dir = Path(out_dir or settings.results_dir / "e2e")
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{pipe.kb.strategy}-{pipe.retriever_name}-{pipe.model}"
    (out_dir / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
