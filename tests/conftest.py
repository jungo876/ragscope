"""Shared fixtures. Everything here is offline: a hashing "embedder" stands in for the
ONNX model so tests run in seconds and CI doesn't download model weights."""

import hashlib
import re

import numpy as np
import pytest

from ragscope.chunking import Chunk
from ragscope.embeddings import normalize


class FakeEmbedder:
    """Bag-of-words hashing vectors: similar wording -> similar vectors."""

    model_name = "fake-hash-embedder"
    dim = 256

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v

    def embed_documents(self, texts, use_cache=True):
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, q):
        return normalize(self._vec(q)[None, :])[0]


class FakeReranker:
    """Scores by word overlap with the query."""

    def score(self, query, texts):
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        return np.array([len(q & set(re.findall(r"[a-z0-9]+", t.lower()))) for t in texts], dtype=np.float32)


@pytest.fixture(autouse=True)
def no_network_llm(monkeypatch):
    """Fail loudly if any test tries to call the real Claude API."""
    def blocked():
        raise RuntimeError("tests must not call the real API; inject a fake llm_call")
    monkeypatch.setattr("ragscope.llm.get_client", blocked)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def toy_chunks():
    texts = {
        "cors": "Use CORSMiddleware with allow_origins to permit cross-origin requests from a browser.",
        "bg": "BackgroundTasks run a function after returning the response, like sending an email.",
        "deps": "Dependency injection with Depends lets you share database connections between endpoints.",
        "files": "UploadFile is better than bytes for large files because it uses a spooled file.",
        "ws": "WebSockets: receive_text raises WebSocketDisconnect when the client closes the connection.",
    }
    return [Chunk(id=k, doc_id=f"{k}.md", text=v, title=k.upper(), breadcrumb=k.upper(), url=f"https://x/{k}/")
            for k, v in texts.items()]
