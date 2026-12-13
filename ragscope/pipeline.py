"""The end-to-end RAG pipeline used by the API, the CLI and the end-to-end eval."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import settings
from .generation import SYSTEM_PROMPT, CitedAnswer, build_user_prompt, cited_ids
from .llm import structured_call
from .retrieval import Hit


@dataclass
class Source:
    id: int
    title: str
    url: str
    text: str
    score: float

    @classmethod
    def from_hit(cls, i: int, h: Hit) -> "Source":
        return cls(i, h.chunk.breadcrumb, h.chunk.url, h.chunk.text, round(h.score, 4))


@dataclass
class RAGResponse:
    question: str
    answer: str | None
    answerable: bool | None
    citations: list[int]
    sources: list[Source]
    timings_ms: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    error: str | None = None
    hits: list = field(default_factory=list, repr=False)  # raw retrieval hits (not serialized)

    def to_dict(self) -> dict:
        from dataclasses import asdict
        d = asdict(self)
        d.pop("hits")
        return d


class RAGPipeline:
    def __init__(self, kb, retriever: str | None = None, top_k: int | None = None,
                 model: str | None = None, effort: str | None = None, llm_call=structured_call):
        self.kb = kb
        self.retriever_name = retriever or settings.retriever
        self.retriever = kb.retriever(self.retriever_name)
        self.top_k = top_k or settings.top_k
        self.model = model or settings.generation_model
        self.effort = effort or settings.generation_effort
        self.llm_call = llm_call  # injectable for tests

    @property
    def config(self) -> dict:
        return {"chunking": self.kb.strategy, "retriever": self.retriever_name, "top_k": self.top_k,
                "model": self.model, "effort": self.effort}

    def retrieve(self, question: str) -> tuple[list[Hit], float]:
        t0 = time.perf_counter()
        hits = self.retriever.search(question, self.top_k)
        return hits, (time.perf_counter() - t0) * 1000

    def ask(self, question: str, generate: bool = True) -> RAGResponse:
        hits, retrieval_ms = self.retrieve(question)
        sources = [Source.from_hit(i, h) for i, h in enumerate(hits, 1)]
        resp = RAGResponse(question, None, None, [], sources,
                           timings_ms={"retrieval": round(retrieval_ms, 1)}, config=self.config, hits=hits)
        if not generate:
            return resp

        t0 = time.perf_counter()
        try:
            result = self.llm_call(model=self.model, effort=self.effort, system=SYSTEM_PROMPT,
                                   user=build_user_prompt(question, hits), schema=CitedAnswer)
        except Exception as e:  # noqa: BLE001 - surface API failures to the caller
            resp.error = f"{type(e).__name__}: {e}"
            return resp
        ans: CitedAnswer = result.parsed
        resp.answer = ans.answer
        resp.answerable = ans.answerable
        resp.citations = cited_ids(ans, len(sources)) if ans.answerable else []
        resp.timings_ms["generation"] = round((time.perf_counter() - t0) * 1000, 1)
        resp.timings_ms["total"] = round(resp.timings_ms["retrieval"] + resp.timings_ms["generation"], 1)
        resp.usage = {"input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                      "cost_usd": round(result.cost_usd, 6), "model": result.model}
        return resp
