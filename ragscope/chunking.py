"""Four chunking strategies. Comparing them is the point of the project.

fixed       Fixed-size character windows with overlap. Ignores document structure.
            The usual tutorial baseline.
structure   Markdown-aware: split on headings, then pack paragraphs up to a size
            limit, never cutting inside a code block.
semantic    Embed consecutive paragraphs; start a new chunk where the topic shifts
            (cosine similarity drops below a per-document percentile).
parent      Hierarchical "small-to-big": small child chunks are indexed for precise
            matching, but the whole parent section is what goes to the LLM.

Every chunk carries a breadcrumb ("Dependencies > First Steps > Import Depends")
and a URL anchor, so answers can cite the exact section.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from .ingest import Document, anchor_url

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")

STRATEGIES = ("fixed", "structure", "semantic", "parent")


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str                     # what is shown to the LLM (and cited)
    title: str                    # document title
    breadcrumb: str               # heading path to this chunk
    url: str
    index_text: str = ""          # what gets embedded / BM25-indexed (defaults to header + text)
    parent_id: str | None = None  # for small-to-big retrieval
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.index_text:
            self.index_text = f"{self.breadcrumb}\n\n{self.text}"

    @property
    def n_tokens(self) -> int:  # rough: ~4 chars per token for English + code
        return max(1, len(self.text) // 4)


def _cid(*parts: str) -> str:
    return hashlib.sha1("\x00".join(parts).encode()).hexdigest()[:12]


# ----------------------------------------------------------- sections ---

@dataclass
class Section:
    breadcrumb: str
    anchor: str | None
    text: str          # body text including its heading line
    start: int         # char offset in the document


def slug(heading: str) -> str:
    s = re.sub(r"[`*_]", "", heading.lower())
    s = re.sub(r"[^\w\s-]", "", s)
    return re.sub(r"[\s]+", "-", s.strip())


def split_sections(doc: Document) -> list[Section]:
    """Split on markdown headings (ignoring '#' lines inside code fences)."""
    sections: list[Section] = []
    stack: list[str] = []
    buf: list[str] = []
    anchor: str | None = None
    start = 0
    pos = 0
    in_fence = False

    def flush():
        body = "\n".join(buf).strip()
        if body:
            crumb = " > ".join([doc.title] + [h for h in stack[1:] if h])
            sections.append(Section(crumb, anchor, body, start))

    for line in doc.text.splitlines(keepends=True):
        stripped = line.rstrip("\n")
        if FENCE_RE.match(stripped):
            in_fence = not in_fence
        m = None if in_fence else HEADING_RE.match(stripped)
        if m:
            flush()
            level, heading = len(m[1]), m[2].replace("`", "")
            stack = stack[: level - 1]
            stack += [""] * (level - 1 - len(stack)) + [heading]  # pad skipped levels
            anchor = slug(heading) if level > 1 else None
            buf, start = [stripped], pos
        else:
            buf.append(stripped)
        pos += len(line)
    flush()
    return sections


def _blocks(text: str) -> list[str]:
    """Paragraph-level blocks; a fenced code block is always one block."""
    blocks, buf, in_fence = [], [], False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        if not in_fence and not line.strip():
            if buf:
                blocks.append("\n".join(buf))
                buf = []
            continue
        buf.append(line)
    if buf:
        blocks.append("\n".join(buf))
    return blocks


def _pack(blocks: list[str], max_chars: int) -> list[str]:
    """Greedily pack blocks into chunks of at most max_chars (oversized blocks are hard-split)."""
    out, cur = [], ""
    for b in blocks:
        pieces = [b] if len(b) <= max_chars else [b[i:i + max_chars] for i in range(0, len(b), max_chars)]
        for p in pieces:
            if cur and len(cur) + len(p) + 2 > max_chars:
                out.append(cur)
                cur = p
            else:
                cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------- strategies ---

def chunk_fixed(docs: Iterable[Document], size: int = 1200, overlap: int = 200) -> list[Chunk]:
    chunks = []
    for doc in docs:
        sections = split_sections(doc)
        step = size - overlap
        for i, start in enumerate(range(0, max(1, len(doc.text) - overlap), step)):
            text = doc.text[start:start + size].strip()
            if not text:
                continue
            sec = next((s for s in reversed(sections) if s.start <= start), sections[0] if sections else None)
            crumb = sec.breadcrumb if sec else doc.title
            url = anchor_url(doc.url, sec.anchor if sec else None)
            chunks.append(Chunk(_cid("fixed", doc.id, str(i)), doc.id, text, doc.title, crumb, url))
    return chunks


def chunk_structure(docs: Iterable[Document], max_chars: int = 1500) -> list[Chunk]:
    chunks = []
    for doc in docs:
        for s_i, sec in enumerate(split_sections(doc)):
            for p_i, text in enumerate(_pack(_blocks(sec.text), max_chars)):
                chunks.append(Chunk(_cid("structure", doc.id, str(s_i), str(p_i)), doc.id, text, doc.title,
                                    sec.breadcrumb, anchor_url(doc.url, sec.anchor)))
    return chunks


def chunk_semantic(docs: Iterable[Document], embed: Callable[[list[str]], np.ndarray],
                   percentile: float = 25, min_chars: int = 300, max_chars: int = 2000) -> list[Chunk]:
    """Break where similarity between neighbouring paragraphs is in the bottom `percentile`."""
    chunks = []
    for doc in docs:
        units: list[tuple[str, Section]] = [(b, sec) for sec in split_sections(doc) for b in _blocks(sec.text)]
        if not units:
            continue
        vecs = embed([u[0] for u in units])
        sims = np.sum(vecs[1:] * vecs[:-1], axis=1) if len(units) > 1 else np.array([])
        threshold = np.percentile(sims, percentile) if len(sims) else 1.0

        groups: list[list[int]] = [[0]]
        for i in range(1, len(units)):
            cur_len = sum(len(units[j][0]) for j in groups[-1])
            topic_shift = sims[i - 1] < threshold and cur_len >= min_chars
            if topic_shift or cur_len + len(units[i][0]) > max_chars:
                groups.append([i])
            else:
                groups[-1].append(i)

        for g_i, g in enumerate(groups):
            sec = units[g[0]][1]
            text = "\n\n".join(units[j][0] for j in g)
            chunks.append(Chunk(_cid("semantic", doc.id, str(g_i)), doc.id, text, doc.title,
                                sec.breadcrumb, anchor_url(doc.url, sec.anchor)))
    return chunks


def chunk_parent(docs: Iterable[Document], child_chars: int = 400, parent_chars: int = 4000) -> list[Chunk]:
    """Children are indexed; each child's `text` is its whole parent section (what the LLM sees)."""
    chunks = []
    for doc in docs:
        for s_i, sec in enumerate(split_sections(doc)):
            for p_i, parent_text in enumerate(_pack(_blocks(sec.text), parent_chars)):
                parent_id = _cid("parent", doc.id, str(s_i), str(p_i))
                for c_i, child in enumerate(_pack(_blocks(parent_text), child_chars)):
                    chunks.append(Chunk(
                        _cid("child", doc.id, str(s_i), str(p_i), str(c_i)), doc.id, parent_text, doc.title,
                        sec.breadcrumb, anchor_url(doc.url, sec.anchor),
                        index_text=f"{sec.breadcrumb}\n\n{child}", parent_id=parent_id,
                    ))
    return chunks


def make_chunks(strategy: str, docs: list[Document], embed=None) -> list[Chunk]:
    if strategy == "fixed":
        return chunk_fixed(docs)
    if strategy == "structure":
        return chunk_structure(docs)
    if strategy == "semantic":
        if embed is None:
            raise ValueError("semantic chunking needs an embedding function")
        return chunk_semantic(docs, embed)
    if strategy == "parent":
        return chunk_parent(docs)
    raise ValueError(f"unknown chunking strategy {strategy!r}; choose from {STRATEGIES}")
