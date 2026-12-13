from pathlib import Path

from ragscope.chunking import chunk_fixed, chunk_parent, chunk_structure, split_sections
from ragscope.ingest import Document, clean_markdown, page_url

RAW = """# Dependencies { #dependencies }

Some <dfn title="x">intro</dfn> text with a [link](../other.md) and ![img](a.png).

## First Steps { #first-steps }

/// tip | Pro tip

Use `Annotated`.

///

{* ../../docs_src/example.py hl[2] *}

::: fastapi.Depends
    options:
        members: true

<svg><path d="M0"/></svg>
Done.
"""


def make_tree(tmp_path: Path) -> Path:
    docs_root = tmp_path / "docs" / "en" / "docs"
    (docs_root / "tutorial").mkdir(parents=True)
    (tmp_path / "docs_src").mkdir()
    (tmp_path / "docs_src" / "example.py").write_text("from fastapi import Depends\n# not a heading\n")
    md = docs_root / "tutorial" / "deps.md"
    md.write_text(RAW)
    return md


def test_clean_markdown(tmp_path):
    md = make_tree(tmp_path)
    out = clean_markdown(md.read_text(), md, md.parent.parent)
    assert "{ #" not in out and "{*" not in out and ":::" not in out and "<" not in out
    assert "# Dependencies" in out and "## First Steps" in out
    assert "**Tip: Pro tip**" in out
    assert "```python\nfrom fastapi import Depends" in out    # include resolved
    assert "a link and ." in out                              # link text kept, image dropped
    assert "intro" in out and "members" not in out


def test_page_url():
    assert page_url("index.md") == "https://fastapi.tiangolo.com/"
    assert page_url("tutorial/dependencies/index.md") == "https://fastapi.tiangolo.com/tutorial/dependencies/"
    assert page_url("tutorial/cors.md") == "https://fastapi.tiangolo.com/tutorial/cors/"


DOC = Document("t.md", "Title", "https://x/t/", """# Title

Intro paragraph.

## Setup

Install it.

```python
# this is a comment, not a heading
x = 1

y = 2
```

### Deep part

Details here.
""")


def test_sections_ignore_comments_in_code():
    secs = split_sections(DOC)
    assert [s.breadcrumb for s in secs] == ["Title", "Title > Setup", "Title > Setup > Deep part"]
    assert secs[1].anchor == "setup" and "# this is a comment" in secs[1].text


def test_structure_chunks_keep_code_blocks_whole():
    chunks = chunk_structure([DOC], max_chars=60)
    code = [c for c in chunks if "x = 1" in c.text]
    assert len(code) == 1 and "y = 2" in code[0].text     # blank line inside the fence didn't split it
    assert code[0].url == "https://x/t/#setup"
    assert all(c.index_text.startswith(c.breadcrumb) for c in chunks)


def test_fixed_chunks_overlap():
    doc = Document("f.md", "F", "u", "word " * 1000)
    chunks = chunk_fixed([doc], size=500, overlap=100)
    assert len(chunks) > 1 and len({c.id for c in chunks}) == len(chunks)
    assert chunks[0].text[-50:].strip() in doc.text[400:600]


def test_parent_children_share_parent_text():
    chunks = chunk_parent([DOC], child_chars=20, parent_chars=4000)
    by_parent = {}
    for c in chunks:
        by_parent.setdefault(c.parent_id, set()).add(c.text)
        assert c.index_text != c.text
    assert all(len(texts) == 1 for texts in by_parent.values())  # every child returns the same parent text
