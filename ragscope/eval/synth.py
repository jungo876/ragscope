"""Synthetic question generation to grow the golden set beyond the hand-written seed.

For each sampled chunk, Claude writes one user-style question, a short answer, and a
verbatim evidence quote. Candidates are kept only if the quote really appears in
the chunk. Output goes to a separate file for a human to review and merge;
synthetic questions are never mixed into the golden set automatically.
"""

from __future__ import annotations

import random
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from ..config import settings
from ..llm import structured_call
from .dataset import coverage

SYSTEM = """\
You write evaluation questions for a documentation search system. Given one \
excerpt from the FastAPI docs, write a question a real developer might ask that \
this excerpt answers. Phrase it in your own words, the way someone would type it \
into a search box, not by copying phrases from the excerpt. Then give a short \
answer and quote, verbatim, the sentence(s) from the excerpt that contain the answer."""


class SynthQA(BaseModel):
    usable: bool = Field(description="False if the excerpt has no clear, self-contained fact worth asking about")
    question: str
    answer: str
    evidence: str = Field(description="Exact quote from the excerpt (copy it character for character)")
    type: str = Field(description="One of: factual, howto, conceptual")


def generate(n: int, strategy: str = "structure", seed: int = 7, out: Path | None = None, log=print) -> Path:
    from ..embeddings import get_embedder
    from ..store import KnowledgeBase

    kb = KnowledgeBase.load_or_build(strategy, get_embedder())
    rng = random.Random(seed)
    pool = [c for c in kb.chunks if len(c.text) > 300 and not c.text.lstrip().startswith("```")]
    rng.shuffle(pool)

    kept: list[dict] = []
    for chunk in pool:
        if len(kept) >= n:
            break
        try:
            r = structured_call(model=settings.generation_model, effort="low", system=SYSTEM,
                                user=f"<excerpt title=\"{chunk.breadcrumb}\">\n{chunk.text}\n</excerpt>", schema=SynthQA)
        except Exception as e:  # noqa: BLE001
            log(f"  skip ({type(e).__name__})")
            continue
        q: SynthQA = r.parsed
        if not q.usable or coverage(q.evidence, chunk.text) < 0.95:
            log("  rejected (unusable or evidence not verbatim)")
            continue
        kept.append({"id": f"s{len(kept) + 1:03d}", "type": q.type, "question": q.question, "answer": q.answer,
                     "docs": [chunk.doc_id], "evidence": [q.evidence], "source": "synthetic, needs review"})
        log(f"  [{len(kept)}/{n}] {q.question}")

    out = Path(out or settings.data_dir / "eval" / "synthetic_candidates.yaml")
    out.write_text(yaml.safe_dump(kept, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
    return out
