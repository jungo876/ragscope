"""Standard IR metrics computed from evidence matches.

For one question, `matches[r]` is the set of evidence spans the rank-(r+1) chunk contains.

recall@k   fraction of the question's evidence spans found anywhere in the top k
hit@k      1 if any evidence span is in the top k
mrr        1 / rank of the first relevant chunk (0 if none in the list)
ndcg@k     rank-discounted gain; a chunk gains only for evidence not already found higher up
"""

from __future__ import annotations

import math

import numpy as np


def recall_at_k(matches: list[set[int]], n_evidence: int, k: int) -> float:
    found = set().union(*matches[:k]) if matches[:k] else set()
    return len(found) / n_evidence if n_evidence else 0.0


def hit_at_k(matches: list[set[int]], k: int) -> float:
    return float(any(matches[:k]))


def mrr(matches: list[set[int]]) -> float:
    for rank, m in enumerate(matches, 1):
        if m:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(matches: list[set[int]], n_evidence: int, k: int) -> float:
    seen: set[int] = set()
    dcg = 0.0
    for rank, m in enumerate(matches[:k], 1):
        new = m - seen
        if new:
            dcg += len(new) / math.log2(rank + 1)
            seen |= new
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(n_evidence, k) + 1))
    return dcg / ideal if ideal else 0.0


def percentile(values: list[float], p: float) -> float:
    return float(np.percentile(values, p)) if values else 0.0
