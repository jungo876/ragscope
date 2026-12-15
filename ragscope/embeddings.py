"""Local embedding + reranking models (ONNX via fastembed: no GPU, no PyTorch).

Embeddings are cached on disk by content hash, so re-running experiments with a
different retriever doesn't re-embed the corpus.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import settings


def _local_model(model_name: str) -> dict:
    """Use a vendored copy from RAGSCOPE_MODELS_DIR if there is one (no download at startup)."""
    if not settings.models_dir:
        return {}
    path = Path(settings.models_dir) / model_name.split("/")[-1]
    return {"specific_model_path": str(path)} if path.is_dir() else {}


class Embedder:
    def __init__(self, model_name: str | None = None, cache_dir: Path | None = None):
        from fastembed import TextEmbedding

        self.model_name = model_name or settings.embedding_model
        self.model = TextEmbedding(self.model_name, **_local_model(self.model_name))
        self.cache_dir = Path(cache_dir or settings.data_dir / "cache" / "embeddings")

    def _key(self, texts: list[str]) -> str:
        h = hashlib.sha1(self.model_name.encode())
        for t in texts:
            h.update(b"\x00" + t.encode("utf-8"))
        return h.hexdigest()[:20]

    def embed_documents(self, texts: list[str], use_cache: bool = True) -> np.ndarray:
        path = self.cache_dir / f"{self._key(texts)}.npy"
        if use_cache and path.exists():
            return np.load(path)
        vecs = np.array(list(self.model.embed(texts, batch_size=32)), dtype=np.float32) if texts \
            else np.zeros((0, 384), dtype=np.float32)
        vecs = normalize(vecs)
        if use_cache:
            # created on first write, so serving works on a read-only filesystem
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(path, vecs)
        return vecs

    def embed_query(self, query: str) -> np.ndarray:
        # bge models use a query instruction prefix; query_embed applies it
        return normalize(np.array(list(self.model.query_embed([query])), dtype=np.float32))[0]


class Reranker:
    def __init__(self, model_name: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name or settings.reranker_model
        self.model = TextCrossEncoder(self.model_name, **_local_model(self.model_name))

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        return np.array(list(self.model.rerank(query, texts, batch_size=16)), dtype=np.float32)


def normalize(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(norms, 1e-12, None)


@lru_cache(maxsize=2)
def get_embedder(model_name: str | None = None) -> Embedder:
    return Embedder(model_name)


@lru_cache(maxsize=2)
def get_reranker(model_name: str | None = None) -> Reranker:
    return Reranker(model_name)
