"""Retrievers: BM25 (lexical), dense (embeddings), hybrid (RRF fusion), and a
cross-encoder reranking stage on top of hybrid.

All retrievers return `Hit`s in rank order. For small-to-big chunking, hits that
share a parent section are collapsed, so the LLM never gets the same section twice.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk

RETRIEVERS = ("bm25", "dense", "hybrid", "hybrid_rerank")

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOP = frozenset("""a an and are as at be by can do does for from how i in is it of on or that the this
to what when where which who why will with you your my me we our""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; snake_case identifiers also yield their parts
    (`response_model` -> response_model, response, model) so code and prose match."""
    out = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok in _STOP:
            continue
        out.append(tok)
        if "_" in tok:
            out.extend(p for p in tok.split("_") if p and p not in _STOP)
    return out


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int = 0


def _ranked(chunks: list[Chunk], scores: np.ndarray, k: int) -> list[Hit]:
    k = min(k, len(chunks))
    if k == 0:
        return []
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [Hit(chunks[i], float(scores[i]), r) for r, i in enumerate(idx, 1)]


def collapse_parents(hits: list[Hit], k: int) -> list[Hit]:
    seen, out = set(), []
    for h in hits:
        key = h.chunk.parent_id or h.chunk.id
        if key in seen:
            continue
        seen.add(key)
        out.append(Hit(h.chunk, h.score, len(out) + 1))
        if len(out) == k:
            break
    return out


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.index_text) for c in chunks])

    def search(self, query: str, k: int) -> list[Hit]:
        return _ranked(self.chunks, np.asarray(self.bm25.get_scores(tokenize(query))), k)


class DenseRetriever:
    name = "dense"

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder):
        assert len(chunks) == len(vectors)
        self.chunks, self.vectors, self.embedder = chunks, vectors, embedder

    def search(self, query: str, k: int) -> list[Hit]:
        q = self.embedder.embed_query(query)
        return _ranked(self.chunks, self.vectors @ q, k)


class HybridRetriever:
    """Reciprocal Rank Fusion: score = sum over retrievers of 1 / (rrf_k + rank).
    Rank-based, so BM25 and cosine scores never need calibrating against each other."""

    name = "hybrid"

    def __init__(self, retrievers: list, rrf_k: int = 60, candidates: int = 50):
        self.retrievers, self.rrf_k, self.candidates = retrievers, rrf_k, candidates

    def search(self, query: str, k: int) -> list[Hit]:
        scores: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for r in self.retrievers:
            for h in r.search(query, self.candidates):
                scores[h.chunk.id] = scores.get(h.chunk.id, 0.0) + 1.0 / (self.rrf_k + h.rank)
                by_id[h.chunk.id] = h.chunk
        best = sorted(scores, key=lambda cid: -scores[cid])[:k]
        return [Hit(by_id[cid], scores[cid], r) for r, cid in enumerate(best, 1)]


class RerankRetriever:
    """Second stage: a cross-encoder reads (query, chunk) pairs together and re-scores
    the top candidates. Slower per document, much better at fine-grained relevance."""

    name = "hybrid_rerank"

    def __init__(self, base, reranker, candidates: int = 30):
        self.base, self.reranker, self.candidates = base, reranker, candidates

    def search(self, query: str, k: int) -> list[Hit]:
        cands = self.base.search(query, self.candidates)
        if not cands:
            return []
        scores = self.reranker.score(query, [h.chunk.index_text for h in cands])
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(cands[i].chunk, float(scores[i]), r) for r, i in enumerate(order, 1)]


class CollapsingRetriever:
    """Wraps a retriever over child chunks and returns unique parent sections."""

    def __init__(self, inner, overfetch: int = 4):
        self.inner, self.overfetch = inner, overfetch
        self.name = inner.name

    def search(self, query: str, k: int) -> list[Hit]:
        return collapse_parents(self.inner.search(query, k * self.overfetch), k)
