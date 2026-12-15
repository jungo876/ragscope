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
    assert r.status_code == 429 and "Answer limit" in r.json()["error"] and r.json()["sources"]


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
    assert d["answer"] is None and d["sources"] and "Retrieval-only" in d["error"]


# --- guards, headers, metrics -------------------------------------------------------------

def test_spoofed_forwarded_for_does_not_bypass_limits(client):
    """With no trusted proxy, X-Forwarded-For is ignored: rotating it gives no fresh bucket."""
    codes = [client.post("/api/ask", json={"question": "cors?"},
                         headers={"X-Forwarded-For": f"203.0.113.{i}"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]


def test_trusted_hops_reads_from_the_right():
    from ragscope.ops import client_ip
    chain = "6.6.6.6, 198.51.100.7, 10.0.0.2"  # forged, real client, our load balancer
    assert client_ip("10.0.0.9", chain, trusted_hops=0) == "10.0.0.9"
    assert client_ip("10.0.0.9", chain, trusted_hops=2) == "198.51.100.7"
    assert client_ip("10.0.0.9", "1.2.3.4", trusted_hops=2) == "10.0.0.9", "chain shorter than hops"


def test_search_compute_limit_refuses_before_work(client, monkeypatch):
    from ragscope.ops import TokenBucket
    monkeypatch.setattr(api.State.guards, "compute", TokenBucket(per_minute=1, burst=1))
    assert client.post("/api/search", json={"question": "cors"}).status_code == 200
    r = client.post("/api/search", json={"question": "cors"})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1


def test_busy_server_returns_503(client):
    g = api.State.guards
    for _ in range(g.slots.limit):
        assert g.slots.acquire()
    try:
        r = client.post("/api/search", json={"question": "cors"})
        assert r.status_code == 503 and "Retry-After" in r.headers
    finally:
        for _ in range(g.slots.limit):
            g.slots.release()


def test_security_headers_and_request_id(client):
    r = client.get("/", headers={"X-Request-ID": "trace-1"})
    assert r.headers["X-Request-ID"] == "trace-1"
    assert r.headers["X-Frame-Options"] == "DENY" and r.headers["X-Content-Type-Options"] == "nosniff"
    assert "script-src" not in r.headers["Content-Security-Policy"], "app pages: scripts from self only"
    assert "cdn.jsdelivr.net" in client.get("/docs").headers["Content-Security-Policy"]
    assert new_id_is_safe(client)


def new_id_is_safe(client) -> bool:
    rid = client.get("/api/live", headers={"X-Request-ID": "x\r\nSet-Cookie: a=b"}).headers["X-Request-ID"]
    return "Set-Cookie" not in rid and len(rid) == 32


def test_metrics(client):
    client.post("/api/ask", json={"question": "How do I allow cross-origin requests?"})
    client.get("/static/app.js")
    m = client.get("/metrics").text
    assert 'ragscope_answers_total{outcome="answered"} 1.0' in m
    assert "ragscope_llm_cost_usd_total 0.005" in m
    assert 'route="/static"' in m and "app.js" not in m, "route templates keep label cardinality bounded"


def test_embedder_starts_on_a_read_only_filesystem(tmp_path, monkeypatch):
    """Serving must not write to disk: the cache folder is only created on the first cached write."""
    import fastembed

    from ragscope.embeddings import Embedder

    monkeypatch.setattr(fastembed, "TextEmbedding", lambda name, **kw: object())
    cache = tmp_path / "cache"
    Embedder("fake/model", cache_dir=cache)
    assert not cache.exists()


def test_vendored_model_folder_is_used_when_present(tmp_path, monkeypatch):
    from ragscope import embeddings

    (tmp_path / "bge-small-en-v1.5").mkdir()
    monkeypatch.setattr(embeddings.settings, "models_dir", str(tmp_path))
    assert embeddings._local_model("BAAI/bge-small-en-v1.5") == {
        "specific_model_path": str(tmp_path / "bge-small-en-v1.5")}
    assert embeddings._local_model("other/missing") == {}
