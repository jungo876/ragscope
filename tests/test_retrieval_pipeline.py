from dataclasses import replace

from conftest import FakeReranker

from ragscope.generation import CitedAnswer, build_user_prompt, cited_ids
from ragscope.llm import LLMResult
from ragscope.pipeline import RAGPipeline
from ragscope.retrieval import (BM25Retriever, CollapsingRetriever, DenseRetriever, Hit, HybridRetriever,
                                RerankRetriever, collapse_parents, tokenize)
from ragscope.store import KnowledgeBase


def test_tokenize_splits_identifiers():
    toks = tokenize("Set response_model in the decorator")
    assert {"response_model", "response", "model", "decorator"} <= set(toks)
    assert "the" not in toks


def test_bm25_and_dense(toy_chunks, embedder):
    assert BM25Retriever(toy_chunks).search("allow_origins cross-origin", 2)[0].chunk.id == "cors"
    dense = DenseRetriever(toy_chunks, embedder.embed_documents([c.index_text for c in toy_chunks]), embedder)
    hits = dense.search("share database connections", 3)
    assert hits[0].chunk.id == "deps" and [h.rank for h in hits] == [1, 2, 3]


def test_hybrid_rrf_rewards_agreement(toy_chunks, embedder):
    bm25 = BM25Retriever(toy_chunks)
    dense = DenseRetriever(toy_chunks, embedder.embed_documents([c.index_text for c in toy_chunks]), embedder)
    hybrid = HybridRetriever([bm25, dense], candidates=5)
    hits = hybrid.search("WebSocketDisconnect when client closes", 5)
    assert hits[0].chunk.id == "ws"
    assert hits[0].score == 2 / 61  # rank 1 in both lists
    assert len({h.chunk.id for h in hits}) == len(hits)


def test_rerank_reorders(toy_chunks):
    class Fixed:
        name = "fixed"

        def search(self, q, k):
            return [Hit(c, 1.0, i) for i, c in enumerate(toy_chunks[:k], 1)]

    hits = RerankRetriever(Fixed(), FakeReranker(), candidates=5).search("UploadFile spooled file bytes", 2)
    assert hits[0].chunk.id == "files" and hits[0].rank == 1


def test_collapse_parents(toy_chunks):
    a, b, c = (replace(toy_chunks[i], parent_id=p) for i, p in ((0, "P1"), (1, "P1"), (2, "P2")))
    hits = [Hit(a, 3, 1), Hit(b, 2, 2), Hit(c, 1, 3)]
    out = collapse_parents(hits, 5)
    assert [h.chunk.parent_id for h in out] == ["P1", "P2"] and [h.rank for h in out] == [1, 2]


def test_knowledge_base_roundtrip(tmp_path, toy_chunks, embedder):
    vecs = embedder.embed_documents([c.index_text for c in toy_chunks])
    kb = KnowledgeBase("structure", toy_chunks, vecs, embedder)
    kb.save(tmp_path)
    kb2 = KnowledgeBase.load("structure", embedder, tmp_path)
    assert [c.id for c in kb2.chunks] == [c.id for c in toy_chunks]
    assert kb2.retriever("hybrid", reranker=FakeReranker()).search("CORS origins", 1)[0].chunk.id == "cors"
    assert isinstance(KnowledgeBase("parent", toy_chunks, vecs, embedder).retriever("bm25"), CollapsingRetriever)


def fake_llm(answer: CitedAnswer):
    calls = []

    def call(**kw):
        calls.append(kw)
        return LLMResult(answer, 1200, 80, 0.0064, kw["model"])

    call.calls = calls
    return call


def test_pipeline_end_to_end(toy_chunks, embedder):
    kb = KnowledgeBase("structure", toy_chunks, embedder.embed_documents([c.index_text for c in toy_chunks]), embedder)
    llm = fake_llm(CitedAnswer(answerable=True, answer="Use CORSMiddleware [1]. See also [9].", citations=[1]))
    pipe = RAGPipeline(kb, retriever="hybrid", top_k=3, model="claude-opus-5-5", llm_call=llm)
    resp = pipe.ask("How do I allow cross-origin requests?")

    assert resp.sources[0].url == "https://x/cors/"
    assert resp.citations == [1]                       # [9] isn't a real source, so it's dropped
    assert resp.usage["cost_usd"] > 0 and "generation" in resp.timings_ms
    prompt = llm.calls[0]["user"]
    assert '<excerpt id="1"' in prompt and "cross-origin" in prompt
    assert "hits" not in resp.to_dict()


def test_pipeline_unanswerable_and_errors(toy_chunks, embedder):
    kb = KnowledgeBase("structure", toy_chunks, embedder.embed_documents([c.index_text for c in toy_chunks]), embedder)
    pipe = RAGPipeline(kb, retriever="bm25", llm_call=fake_llm(
        CitedAnswer(answerable=False, answer="The docs don't cover Kafka.", citations=[1])))
    resp = pipe.ask("How do I configure Kafka?")
    assert resp.answerable is False and resp.citations == []

    def boom(**kw):
        raise ConnectionError("down")

    resp = RAGPipeline(kb, retriever="bm25", llm_call=boom).ask("anything")
    assert resp.error and resp.sources  # sources still returned when generation fails


def test_cited_ids_and_prompt(toy_chunks):
    hits = [Hit(c, 1.0, i) for i, c in enumerate(toy_chunks[:2], 1)]
    assert cited_ids(CitedAnswer(answerable=True, answer="a [2] b [2][1] c [0]", citations=[]), 2) == [1, 2]
    p = build_user_prompt('Is "x" <ok>?', hits)
    assert p.count("<excerpt ") == 2 and p.endswith('<question>Is "x" <ok>?</question>')
