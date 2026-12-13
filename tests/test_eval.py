from pathlib import Path

import pytest

from ragscope.config import settings
from ragscope.eval.dataset import QAItem, coverage, load_golden, matched_evidence
from ragscope.eval.metrics import hit_at_k, mrr, ndcg_at_k, recall_at_k
from ragscope.ingest import read_jsonl


def test_metrics():
    matches = [set(), {0}, set(), {0, 1}]
    assert recall_at_k(matches, 2, 1) == 0
    assert recall_at_k(matches, 2, 2) == 0.5
    assert recall_at_k(matches, 2, 4) == 1.0
    assert hit_at_k(matches, 1) == 0 and hit_at_k(matches, 2) == 1
    assert mrr(matches) == 0.5
    assert mrr([set(), set()]) == 0
    assert ndcg_at_k([{0}], 1, 5) == pytest.approx(1.0)
    assert 0 < ndcg_at_k(matches, 2, 5) < 1


def test_coverage_ignores_markdown_and_case():
    text = "Notice that **`status_code`** is a parameter of the decorator method."
    assert coverage("notice that status_code is a parameter", text) == 1.0
    assert coverage("completely different sentence about cats", text) < 0.5


def test_matched_evidence():
    item = QAItem("x", "factual", "q", evidence=["install python-multipart first", "forms are not JSON"])
    assert matched_evidence(item, "To use forms, first install `python-multipart`.") == set()  # wrong order
    assert matched_evidence(item, "You must install python-multipart first.") == {0}


@pytest.fixture(scope="module")
def corpus():
    return {d.id: d for d in read_jsonl(settings.corpus_path)}


def test_golden_set_is_valid(corpus):
    """Every evidence span must appear verbatim in its document, or the metrics are meaningless."""
    items = load_golden(settings.golden_path)
    assert sum(i.answerable for i in items) >= 50
    assert sum(not i.answerable for i in items) >= 10
    for it in items:
        if not it.answerable:
            assert not it.evidence
            continue
        assert it.evidence and it.answer, it.id
        for ev in it.evidence:
            assert max(coverage(ev, corpus[d].text) for d in it.docs) >= 0.95, (it.id, ev)


def test_corpus_is_clean(corpus):
    assert len(corpus) > 100
    for d in corpus.values():
        assert d.url.startswith("https://fastapi.tiangolo.com/")
        assert "{ #" not in d.text and "<svg" not in d.text
