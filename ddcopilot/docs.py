"""Document loading and structure-aware chunking for Markdown (with optional
YAML-style front matter), plain text and PDF files."""
from __future__ import annotations

import re
from pathlib import Path

from .retrieval import Chunk

FRONT_RE = re.compile(r"\A---\n(.*?)\n---\n", re.S)
HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")


def parse_front_matter(text: str) -> tuple[dict, str]:
    m = FRONT_RE.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            v = v.strip().strip('"')
            if v.startswith("[") and v.endswith("]"):
                v = [x.strip().strip('"') for x in v[1:-1].split(",") if x.strip()]
            meta[k.strip()] = v
    return meta, text[m.end():]


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


def split_sections(body: str) -> list[tuple[str, str, int]]:
    """Split Markdown by headings. Returns (heading path, text, start line)."""
    sections, stack, buf, start = [], [], [], 1
    for n, line in enumerate(body.splitlines(), 1):
        m = HEADING_RE.match(line)
        if m:
            if "".join(buf).strip():
                sections.append((" > ".join(stack), "\n".join(buf).strip(), start))
            level = len(m.group(1))
            stack = stack[: level - 1] + [m.group(2).strip()]
            buf, start = [], n
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((" > ".join(stack), "\n".join(buf).strip(), start))
    return sections


def window(text: str, max_words: int = 180, overlap: int = 40) -> list[str]:
    """Split long sections into overlapping windows, never splitting a Markdown
    table (financial tables must stay intact to be useful)."""
    blocks, cur = [], []
    for para in re.split(r"\n\s*\n", text):
        words = len(para.split())
        if cur and sum(len(p.split()) for p in cur) + words > max_words:
            blocks.append("\n\n".join(cur))
            tail = " ".join(" ".join(cur).split()[-overlap:]) if not para.lstrip().startswith("|") else ""
            cur = [tail] if tail and not cur[-1].lstrip().startswith("|") else []
        cur.append(para)
    if cur:
        blocks.append("\n\n".join(cur))
    return [b.strip() for b in blocks if b.strip()]


def chunk_markdown(path: Path, root: Path, max_words: int = 180) -> list[Chunk]:
    meta, body = parse_front_matter(read_text(path))
    doc_id = path.stem
    title = meta.get("title", doc_id.replace("_", " ").title())
    rel = str(path.relative_to(root)) if path.is_relative_to(root) else path.name
    chunks = []
    for heading, text, line in split_sections(body):
        for part in window(text, max_words):
            chunks.append(Chunk(
                id=f"{doc_id}#{len(chunks) + 1}", doc_id=doc_id,
                title=f"{title} > {heading}" if heading else title,
                text=part, source=rel, meta={**meta, "section": heading, "line": line}))
    return chunks


def load_corpus(root: Path, patterns=("*.md", "*.txt", "*.pdf")) -> list[Chunk]:
    chunks: list[Chunk] = []
    for pat in patterns:
        for p in sorted(root.rglob(pat)):
            chunks += chunk_markdown(p, root)
    return chunks
