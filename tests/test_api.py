import pytest
from fastapi.testclient import TestClient

from ragscope import api
from ragscope.generation import CitedAnswer
from ragscope.llm import LLMResult
from ragscope.pipeline import RAGPipeline
from ragscope.store import KnowledgeBase


@pytest.fixture
def client(toy_chunks, embedder, monkeypatch):
    kb = KnowledgeBase("structure", toy_chunks, embedder.embed_documents([c.index_text for c in toy_chunks]), embedder)

    def llm(**kw):
        return LLMResult(CitedAnswer(answerable=True, answer="Use CORSMiddleware [1].", citations=[1]),
                         1000, 50, 0.005, kw["model"])

    monkeypatch.setattr(api.State, "kbs", {"structure": kb})
    monkeypatch.setattr(api.State, "pipeline", RAGPipeline(kb, retriever="hybrid", llm_call=llm))
    monkeypatch.setattr(api.settings, "rate_limit_per_minute", 2)
    monkeypatch.setattr(api.settings, "chunking", "structure")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    with TestClient(api.app) as c:
        yield c


def test_health_and_ui(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["indexes"] == {"structure": 5} and h["llm_enabled"]
    assert "ragscope" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_ask(client):
    r = client.post("/api/ask", json={"question": "How do I allow cross-origin requests?"})
    d = r.json()
    assert r.status_code == 200, d
    assert d["answer"].startswith("Use CORSMiddleware") and d["citations"] == [1]
    assert d["sources"][0]["url"].startswith("https://x/")


def test_rate_limit(client):
    for _ in range(2):
        assert client.post("/api/ask", json={"question": "cors?"}).status_code == 200
    r = client.post("/api/ask", json={"question": "cors?"})
    assert r.status_code == 429 and "Rate limit" in r.json()["error"] and r.json()["sources"]


def test_validation(client):
    assert client.post("/api/ask", json={"question": "x"}).status_code == 422
    assert client.post("/api/ask", json={"question": "valid question", "retriever": "nope"}).status_code == 400
    assert client.post("/api/search", json={"question": "cors", "chunking": "semantic"}).status_code == 400


def test_search(client):
    d = client.post("/api/search", json={"question": "WebSocketDisconnect", "retriever": "bm25", "top_k": 2}).json()
    assert d["hits"][0]["title"] == "WS" and len(d["hits"]) == 2


def test_no_api_key_falls_back_to_retrieval(client, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    d = client.post("/api/ask", json={"question": "cors origins"}).json()
    assert d["answer"] is None and d["sources"] and "disabled" in d["error"]
