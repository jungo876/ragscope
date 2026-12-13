"""Turn the raw FastAPI docs (mkdocs markdown) into clean documents.

The raw docs are messy in ways that matter for retrieval:
- code examples live in separate files, pulled in with `{* ../../docs_src/x.py hl[3] *}`
- mkdocs admonitions (`/// tip | Title` ... `///`), heading anchors (`{ #anchor }`)
- inline HTML (<dfn>, <abbr>, SVG diagrams), images, and auto-generated API pages

Output: one JSON line per document with clean markdown text and its public URL,
so answers can cite the exact page.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

BASE_URL = "https://fastapi.tiangolo.com"
EXCLUDE = (
    "reference/", "release-notes.md", "fastapi-people.md", "management", "external-links.md",
    "newsletter.md", "_llm-test.md", "agent-banner.md", "contributing.md", "help-fastapi.md",
    "translation-banner.md",
)

INCLUDE_RE = re.compile(r"^\{\*\s+(\S+)(?:\s+[^*]*)?\*\}\s*$", re.M)          # {* path hl[..] *}
OLD_INCLUDE_RE = re.compile(r"\{!>?\s*(\S+?)\s*!\}")                          # {!> path !}
ANCHOR_RE = re.compile(r"\s*\{\s*#[\w-]+\s*\}\s*$")
ADMONITION_OPEN_RE = re.compile(r"^/{3,}\s*(\w+)(?:\s*\|\s*(.+))?\s*$")
ADMONITION_CLOSE_RE = re.compile(r"^/{3,}\s*$")
SVG_RE = re.compile(r"<svg\b.*?</svg>", re.S | re.I)
TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
FENCE_RE = re.compile(r"^(```|~~~)")


@dataclass
class Document:
    id: str          # path relative to docs root, e.g. "tutorial/dependencies/index.md"
    title: str
    url: str
    text: str        # cleaned markdown


def page_url(rel: str) -> str:
    p = rel[:-3] if rel.endswith(".md") else rel
    if p == "index":
        return BASE_URL + "/"
    if p.endswith("/index"):
        p = p[: -len("/index")]
    return f"{BASE_URL}/{p}/"


def anchor_url(doc_url: str, anchor: str | None) -> str:
    return f"{doc_url}#{anchor}" if anchor else doc_url


def _resolve_include(path: str, md_file: Path, docs_root: Path) -> str:
    # mkdocs resolves include paths relative to docs/en/ (the parent of the docs root)
    for base in (docs_root.parent, md_file.parent, docs_root):
        target = (base / path).resolve()
        if target.is_file():
            break
    else:
        return ""
    code = target.read_text(encoding="utf-8", errors="replace").strip()
    lang = "python" if target.suffix == ".py" else target.suffix.lstrip(".")
    return f"```{lang}\n{code}\n```"


def clean_markdown(raw: str, md_file: Path, docs_root: Path) -> str:
    raw = INCLUDE_RE.sub(lambda m: _resolve_include(m[1], md_file, docs_root), raw)
    raw = OLD_INCLUDE_RE.sub(lambda m: _resolve_include(m[1], md_file, docs_root), raw)
    raw = SVG_RE.sub("", raw)

    out: list[str] = []
    in_fence = False
    skip_mkdocstrings = False
    for line in raw.splitlines():
        if FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        if line.startswith(":::"):           # mkdocstrings directive + its indented options
            skip_mkdocstrings = True
            continue
        if skip_mkdocstrings:
            if line.startswith((" ", "\t")) or not line.strip():
                continue
            skip_mkdocstrings = False
        if m := ADMONITION_OPEN_RE.match(line):
            kind, title = m[1].capitalize(), (m[2] or "").strip()
            out.append(f"**{kind}{': ' + title if title else ''}**")
            continue
        if ADMONITION_CLOSE_RE.match(line):
            continue
        if line.startswith("#"):
            line = ANCHOR_RE.sub("", line)
        line = IMAGE_RE.sub("", line)
        line = LINK_RE.sub(r"\1", line)
        line = TAG_RE.sub("", line)
        out.append(line.rstrip())

    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_docs(docs_root: Path) -> list[Document]:
    docs_root = Path(docs_root).resolve()
    docs = []
    for md in sorted(docs_root.rglob("*.md")):
        rel = md.relative_to(docs_root).as_posix()
        if any(rel.startswith(e) or rel == e for e in EXCLUDE):
            continue
        raw = md.read_text(encoding="utf-8", errors="replace")
        text = clean_markdown(raw, md, docs_root)
        if len(text) < 200:  # banners, stubs
            continue
        title_match = re.search(r"^#\s+(.+)$", raw, re.M)
        title = ANCHOR_RE.sub("", title_match[1]).strip() if title_match else rel
        title = TAG_RE.sub("", LINK_RE.sub(r"\1", title)).replace("`", "")
        docs.append(Document(rel, title, page_url(rel), text))
    return docs


def write_jsonl(docs: list[Document], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            f.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[Document]:
    with open(path, encoding="utf-8") as f:
        return [Document(**json.loads(line)) for line in f if line.strip()]
