"""Builds, saves and loads the searchable knowledge base for one chunking strategy.

data/index/<strategy>/chunks.jsonl   chunk text + metadata
data/index/<strategy>/vectors.npy    normalized embeddings, row-aligned with chunks
The BM25 index is rebuilt at load time (about a second for this corpus).

A flat numpy matrix is the right tool at this scale (a few thousand chunks, ~1 ms
per query). Past ~1M chunks you'd swap DenseRetriever for FAISS/HNSW or a vector DB.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk, make_chunks
from .config import settings
from .ingest import read_jsonl
from .retrieval import (BM25Retriever, CollapsingRetriever, DenseRetriever, HybridRetriever,
                        RerankRetriever)


class KnowledgeBase:
    def __init__(self, strategy: str, chunks: list[Chunk], vectors: np.ndarray, embedder):
        self.strategy, self.chunks, self.vectors, self.embedder = strategy, chunks, vectors, embedder
        self.bm25 = BM25Retriever(chunks)
        self.dense = DenseRetriever(chunks, vectors, embedder)
        self._retrievers: dict[str, object] = {}

    # -- construction --------------------------------------------------
    @classmethod
    def build(cls, strategy: str, embedder, corpus_path: Path | None = None) -> "KnowledgeBase":
        docs = read_jsonl(corpus_path or settings.corpus_path)
        chunks = make_chunks(strategy, docs, embed=embedder.embed_documents)
        vectors = embedder.embed_documents([c.index_text for c in chunks])
        return cls(strategy, chunks, vectors, embedder)

    def save(self, index_dir: Path | None = None) -> Path:
        d = Path(index_dir or settings.index_dir) / self.strategy
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "chunks.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        np.save(d / "vectors.npy", self.vectors)
        (d / "meta.json").write_text(json.dumps({
            "strategy": self.strategy, "n_chunks": len(self.chunks),
            "embedding_model": self.embedder.model_name,
        }, indent=2), encoding="utf-8")
        return d

    @classmethod
    def load(cls, strategy: str, embedder, index_dir: Path | None = None) -> "KnowledgeBase":
        d = Path(index_dir or settings.index_dir) / strategy
        if not (d / "chunks.jsonl").exists():
            raise FileNotFoundError(f"no index for '{strategy}' at {d}. Run: ragscope build-index")
        with open(d / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        return cls(strategy, chunks, np.load(d / "vectors.npy"), embedder)

    @classmethod
    def load_or_build(cls, strategy: str, embedder) -> "KnowledgeBase":
        try:
            return cls.load(strategy, embedder)
        except FileNotFoundError:
            kb = cls.build(strategy, embedder)
            kb.save()
            return kb

    # -- retrieval -------------------------------------------------------
    def retriever(self, name: str, reranker=None):
        if name in self._retrievers:
            return self._retrievers[name]
        if name == "bm25":
            r = self.bm25
        elif name == "dense":
            r = self.dense
        elif name == "hybrid":
            r = HybridRetriever([self.bm25, self.dense])
        elif name == "hybrid_rerank":
            if reranker is None:
                from .embeddings import get_reranker
                reranker = get_reranker()
            r = RerankRetriever(HybridRetriever([self.bm25, self.dense]), reranker)
        else:
            raise ValueError(f"unknown retriever {name!r}")
        if self.strategy == "parent":
            r = CollapsingRetriever(r)
        self._retrievers[name] = r
        return r
