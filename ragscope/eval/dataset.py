"""Golden dataset loading and evidence matching.

Relevance is judged by evidence spans, not chunk ids: a chunk is relevant to an
evidence span if it contains (almost all of) that span, in order. That's what
lets us compare chunking strategies fairly, since each one cuts the corpus differently.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import yaml

_WORD_RE = re.compile(r"[a-z0-9]+")
MATCH_THRESHOLD = 0.8   # fraction of the evidence's tokens that must appear, in order


@dataclass
class QAItem:
    id: str
    type: str
    question: str
    answer: str = ""
    docs: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


def load_golden(path: Path) -> list[QAItem]:
    path = Path(path)
    if path.suffix in (".yaml", ".yml"):
        rows = yaml.safe_load(path.read_text(encoding="utf-8"))
    else:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fields = QAItem.__dataclass_fields__
    items = [QAItem(**{k: v for k, v in r.items() if k in fields}) for r in rows]
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids in golden set")
    return items


def tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def coverage(evidence: str, text: str) -> float:
    """Fraction of evidence tokens found in `text` as in-order runs."""
    ev, tx = tokens(evidence), tokens(text)
    if not ev:
        return 0.0
    if " ".join(ev) in " ".join(tx):
        return 1.0
    sm = SequenceMatcher(None, ev, tx, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(ev)


def matched_evidence(item: QAItem, text: str) -> set[int]:
    """Indices of the item's evidence spans that `text` contains."""
    return {i for i, ev in enumerate(item.evidence) if coverage(ev, text) >= MATCH_THRESHOLD}
