"""Turn the extracted blocks into chunks for retrieval.

Rules:
- A chunk never crosses a section boundary, so its section and page are always right.
- Tables, figures and formulas are always their own chunk and are never split.
- Definitions, worked examples, key ideas and chapter summaries are blocks that are never split;
  short neighbouring blocks in the same section are packed together up to ~TARGET_WORDS.
- A chunk never packs paragraphs from two pages. An ordinary paragraph is cut at a page break when
  a sentence ends there. A box (definition, worked example, key idea) or a sentence that runs over
  a page break stays whole, and extra["page_starts"] records where each page's text begins, so the
  answer can cite the page the fact is printed on (see Chunk.page_parts and rag.pick_pages).
- Every chunk keeps: section, chapter, page (where it starts), pages, type and label.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .extract import Block

TARGET_WORDS = 220
MAX_WORDS = 380


@dataclass
class Chunk:
    id: int
    type: str          # text | table | figure | formula
    section: str
    chapter: str
    page: int
    pages: list
    label: str
    text: str          # what the language model reads
    search_text: str   # what the retriever matches against (adds section names, table rows as sentences)
    extra: dict = field(default_factory=dict)

    def source(self, page: int | None = None) -> dict:
        """The public source entry. Formula labels ("Equation 4.1.1") are kept for search but not
        shown: the brief asks for a table or figure label, or an empty string."""
        label = self.label if self.type in ("table", "figure") else ""
        return {"section": self.section, "page": page or self.page, "type": self.type, "label": label}

    def page_parts(self) -> list[tuple[int, str]]:
        """[(page, text printed on that page), ...]; one item unless the chunk runs over a page break."""
        starts = self.extra.get("page_starts") or [[self.page, 0]]
        out = []
        for i, (pg, off) in enumerate(starts):
            end = starts[i + 1][1] if i + 1 < len(starts) else len(self.text)
            out.append((int(pg), self.text[off:end]))
        return out

    def text_with_pages(self) -> str:
        """The text for the language model, with a marker where a new page starts."""
        parts = self.page_parts()
        if len(parts) == 1:
            return self.text
        return " ".join((f"[PDF page {pg} starts here] " if i else "") + t.strip() for i, (pg, t) in enumerate(parts))

    def header(self) -> str:
        bits = [self.type]
        if self.label:
            bits.append(self.label)
        bits.append(f"section {self.section}")
        pages = sorted(set(self.pages or [self.page]))
        bits.append(f"page {pages[0]}" if len(pages) == 1 else f"pages {pages[0]}-{pages[-1]}")
        return ", ".join(bits)


def _words(s: str) -> int:
    return len(s.split())


def _table_sentences(rows: list[list[str]]) -> str:
    """'Kernel SVM: Interpretability low; Needs scaling yes; Scales to big data slow; ...'"""
    if not rows or len(rows) < 2:
        return ""
    header = rows[0]
    out = []
    for r in rows[1:]:
        name = r[0] or "row"
        parts = [f"{h or 'value'} {c}" for h, c in zip(header[1:], r[1:]) if c]
        out.append(f"{name}: " + "; ".join(parts) + ".")
    return " ".join(out)


def build_chunks(blocks: list[Block], figure_descriptions: dict | None = None) -> list[Chunk]:
    figure_descriptions = figure_descriptions or {}
    chunks: list[Chunk] = []
    buf: list[Block] = []

    def add(type_, section, chapter, page, pages, label, text, search_text, extra=None):
        chunks.append(Chunk(len(chunks), type_, section, chapter, page, sorted(set(pages)), label,
                            text.strip(), search_text.strip(), extra or {}))

    def joined(blocks_: list[Block]) -> tuple[str, list]:
        """Join blocks with blank lines and carry each block's page starts over to the joined text."""
        text, starts = "", []
        for b in blocks_:
            if text:
                text += "\n\n"
            base = len(text)
            for pg, off in b.extra.get("page_starts") or [[b.page, 0]]:
                if not starts or starts[-1][0] != pg:
                    starts.append([pg, base + off])
            text += b.text
        return text, starts

    def flush():
        if not buf:
            return
        text, starts = joined(buf)
        pages = [p for b in buf for p in (b.pages or [b.page])]
        add("text", buf[0].section, buf[0].chapter, buf[0].page, pages, "", text,
            f"{buf[0].chapter} | {buf[0].section}\n{text}", {"page_starts": starts})
        buf.clear()

    for b in blocks:
        if b.type == "text":
            # a new page also starts a new chunk, so the page reported for a chunk is the page its text is on
            if buf and (b.section != buf[0].section or b.page != buf[-1].pages[-1]
                        or _words(" ".join(x.text for x in buf)) + _words(b.text) > MAX_WORDS
                        or _words(" ".join(x.text for x in buf)) >= TARGET_WORDS):
                flush()
            buf.append(b)
            continue
        flush()
        if b.type == "table":
            rows = b.extra.get("rows", [])
            add("table", b.section, b.chapter, b.page, [b.page], b.label, b.text,
                f"{b.chapter} | {b.section}\n{b.label} {b.caption}\n{_table_sentences(rows)}", {"rows": rows})
        elif b.type == "figure":
            desc = figure_descriptions.get(b.label, "")
            words = b.extra.get("figure_text", "")
            text = b.caption
            if desc:
                text += f"\nDescription of the figure: {desc}"
            if words:
                text += f"\nWords printed inside the figure: {words}"
            add("figure", b.section, b.chapter, b.page, [b.page], b.label, text,
                f"{b.chapter} | {b.section}\n{text}", {"image": b.extra.get("image", ""), "described": bool(desc)})
        elif b.type == "formula":
            add("formula", b.section, b.chapter, b.page, b.pages or [b.page], b.label, b.text,
                f"{b.chapter} | {b.section}\n{b.label} formula equation\n{b.text}",
                {"page_starts": b.extra.get("page_starts") or [[b.page, 0]]})
    flush()
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=1), encoding="utf-8")


def load_chunks(path: Path) -> list[Chunk]:
    return [Chunk(**d) for d in json.loads(path.read_text(encoding="utf-8"))]


LABEL_RE = re.compile(r"\b(table|figure|fig\.?|equation|eq\.?)\s*\(?((?:\d+|[A-Z])\.\d+\.\d+)\)?", re.I)


def labels_in(question: str) -> list[str]:
    """'What does Table A.1.1 say' -> ['Table A.1.1']"""
    out = []
    for kind, num in LABEL_RE.findall(question):
        k = kind.lower().rstrip(".")
        k = {"fig": "Figure", "eq": "Equation"}.get(k, k.capitalize())
        out.append(f"{k} {num.upper()}")
    return out
