"""Read the PDF and turn every page into ordered content blocks.

Each block is one of four types:
  text     - a definition, a paragraph, a worked example, a key idea, a summary, an exercise list
  table    - a whole table (rows and columns kept together, stored as Markdown)
  figure   - a figure: its caption, the words drawn inside it, and (later) a description
  formula  - a block that contains a numbered equation such as (2.2.1)

Every block carries its section ("3.5 Regularisation"), its PDF page (1-48) and, for tables,
figures and formulas, its number ("Table 3.5.1", "Figure 7.1.1", "Equation 2.2.1").

The layout rules below come from looking at this book's pages (see scripts/show_extraction.py):
body text is ~10 pt Palladio; section headings are ~14 pt bold; captions start with a bold
"Figure X.Y.Z." or "Table X.Y.Z."; text inside figures and tables is smaller than 9.5 pt;
the running header sits above y=35 and chapter-opening page numbers below y=675.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

HEADER_MAX_Y = 35.0
FOOTER_MIN_Y = 675.0
BODY_MIN_SIZE = 9.5
HEADING_MIN_SIZE = 13.0
CHAPTER_TITLE_MIN_SIZE = 20.0
CAPTION_GAP = 14.0          # caption continuation lines are ~11.6 pt apart
PARAGRAPH_GAP = 18.0        # a bigger vertical gap starts a new block
BOX_INDENT = 5.0            # definitions, worked examples and key ideas are indented boxes
SKIP_PAGES = {3, 4}         # table of contents: book page numbers there differ from PDF pages

SECTION_RE = re.compile(r"^((?:\d+|[A-Z])\.\d+)\s+(.+)$")
CAPTION_RE = re.compile(r"^(Figure|Table)\s+((?:\d+|[A-Z])\.\d+\.\d+)\.")
EQ_LABEL_RE = re.compile(r"^\(((?:\d+|[A-Z])\.\d+\.\d+)\)$")
HYPHENATED: set[str] = set()   # filled from the whole book in parse_document
COMPOUND_FIRST = {"long", "short", "high", "low", "well", "self", "cross", "non", "semi",
                  "multi", "real", "medium", "small", "large", "mini", "two", "three", "five"}


def join_wrapped(a: str, b: str) -> str:
    """Join two pieces of a wrapped line: "func-" + "tion" -> "function", "long-" + "term" -> "long-term"."""
    if not a:
        return b
    if not b:
        return a
    if a.endswith("-") and b[:1].islower():
        head = re.findall(r"[\w]+-$", a)
        tail = re.findall(r"^[\w]+", b)
        compound_first = head and head[0][:-1].lower() in COMPOUND_FIRST
        if head and tail and (compound_first or (head[0] + tail[0]).lower() in HYPHENATED):
            return a + b
        return a[:-1] + b
    return a + " " + b


@dataclass
class Line:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    spans: list
    text: str
    size: float
    bold: bool
    used: bool = False

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class Block:
    type: str                      # text | table | figure | formula
    page: int
    section: str
    chapter: str
    text: str
    label: str = ""                # "Table 3.5.1", "Figure 7.1.1", "Equation 2.2.1" or ""
    caption: str = ""
    pages: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- reading lines
def _clean(s: str) -> str:
    s = s.replace(" ", " ").replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


def read_lines(page: pymupdf.Page, pno: int) -> list[Line]:
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        for l in b["lines"]:
            spans = [s for s in l["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = _clean("".join(s["text"] for s in l["spans"]))
            first = spans[0]
            x0, y0, x1, y1 = l["bbox"]
            if y0 < HEADER_MAX_Y:
                continue  # running header
            if y0 > FOOTER_MIN_Y and text.isdigit():
                continue  # page number at the foot of a chapter-opening page
            out.append(Line(pno, x0, y0, x1, y1, l["spans"], text, round(first["size"], 1),
                            "Bold" in first["font"]))
    out.sort(key=lambda ln: (round(ln.y0), ln.x0))
    return out


# ----------------------------------------------------------------------------- formulas
def _formula_text(line: Line) -> str:
    """Join spans, writing small raised spans as powers: e + (-z small) -> e^(-z)."""
    out, small = "", False
    for s in line.spans:
        t = s["text"]
        is_small = s["size"] < 8.5 and t.strip() not in {"", "."}
        if is_small and not small:
            out += "^("
        if not is_small and small:
            out += ")"
        out += t
        small = is_small
    if small:
        out += ")"
    return _clean(out).rstrip(" .")


def merge_equations(lines: list[Line]) -> list[Line]:
    """Replace the lines of each numbered display equation by one line 'formula (x.y.z)'.

    A fraction is printed as a numerator line and a denominator line, so they are joined
    as '(numerator) / (denominator)'. The equation number line marks the band.
    """
    labels = [ln for ln in lines if EQ_LABEL_RE.match(ln.text)]
    for lab in labels:
        band = [ln for ln in lines if ln is not lab and not ln.used and ln.x1 <= lab.x0 + 1
                and abs(ln.cy - lab.cy) < 16 and ln.size >= BODY_MIN_SIZE - 1]
        band = [ln for ln in band if ln.text not in {"."}]
        if not band:
            continue
        band.sort(key=lambda ln: ln.y0)
        main = next((ln for ln in band if "=" in ln.text), band[0])
        others = sorted((ln for ln in band if ln is not main), key=lambda ln: ln.y0)
        text = _formula_text(main)
        stacked = (len(others) >= 2 and others[-1].y0 - others[0].y0 > 3
                   and min(others[0].x1, others[-1].x1) > max(others[0].x0, others[-1].x0))
        if stacked:
            # "sigmoid(z) =" on the left, then a stacked fraction: 1 over (1 + e^(-z))
            num = " ".join(_formula_text(o) for o in others[:-1])
            text = f"{text} ({num}) / ({_formula_text(others[-1])})"
        elif others and others[0].y0 > main.y0 + 5:
            # the numerator is on the "=" line and the denominator sits below it (Bayes' theorem)
            lhs, _, rhs = text.partition("=")
            text = f"{lhs.strip()} = ({rhs.strip()}) / ({' '.join(_formula_text(o) for o in others)})"
        text = re.sub(r" −(?=\S)", " − ", text)
        number = EQ_LABEL_RE.match(lab.text).group(1)
        for ln in band:
            ln.used = True
        lab.used = True
        for ln in lines:  # the lone full stop after a display equation
            if ln.text == "." and abs(ln.cy - lab.cy) < 16:
                ln.used = True
        merged = Line(lab.page, min(l.x0 for l in band), min(l.y0 for l in band), lab.x1,
                      max(l.y1 for l in band), [], f"{text}. (Equation {number})", 10.0, False)
        merged.spans = [{"text": merged.text, "size": 10.0, "font": "formula"}]
        merged.extra_eq = number  # type: ignore[attr-defined]
        lines.append(merged)
    lines[:] = [ln for ln in lines if not ln.used]
    lines.sort(key=lambda ln: (round(ln.y0), ln.x0))
    return lines


# ----------------------------------------------------------------------------- tables
def table_to_markdown(rows_lines: list[Line]) -> tuple[str, list[list[str]]]:
    """Rebuild a booktabs table (horizontal rules only) from its text lines.

    Columns: the x-ranges covered by the text of all rows except the first, merged where they
    overlap; the white gaps between them are the column gutters. (LaTeX justifies text inside
    narrow cells, so one cell can be split into several pieces; other rows fill those gaps.)
    Rows: lines on the same baseline. A line whose cells all start in lower case, or whose
    first cell is empty and which fills fewer than half the columns, is the wrapped second
    line of the row above ("Radial basis func-" + "tion"), so it is merged into that row.
    """
    rows: list[list[Line]] = []
    for ln in sorted(rows_lines, key=lambda l: (l.y0, l.x0)):
        if rows and abs(rows[-1][0].y0 - ln.y0) < 3:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    if not rows:
        return "", []
    sample = [ln for r in (rows[1:] or rows) for ln in r]
    spans = sorted((ln.x0, ln.x1) for ln in sample)
    cols: list[list[float]] = []
    for x0, x1 in spans:
        if cols and x0 <= cols[-1][1] + 4:
            cols[-1][1] = max(cols[-1][1], x1)
        else:
            cols.append([x0, x1])

    def col_of(ln: Line) -> int:
        overlap = [max(0.0, min(ln.x1, c[1]) - max(ln.x0, c[0])) for c in cols]
        if sum(1 for o in overlap if o > 0) == 1:
            return overlap.index(max(overlap))
        cx = (ln.x0 + ln.x1) / 2  # a header that spans several columns: use its centre
        return min(range(len(cols)), key=lambda i: 0 if cols[i][0] <= cx <= cols[i][1]
                   else min(abs(cx - cols[i][0]), abs(cx - cols[i][1])))

    join = join_wrapped

    grid: list[list[str]] = []
    for r in rows:
        cells = [""] * len(cols)
        for ln in sorted(r, key=lambda l: l.x0):
            i = col_of(ln)
            cells[i] = join(cells[i], ln.text)
        filled = [c for c in cells if c]
        lower = all(not c[:1].isupper() for c in filled)
        continuation = grid and len(filled) < len(cols) and (
            lower or (not cells[0] and len(filled) <= len(cols) / 2))
        if continuation:
            grid[-1] = [join(p, c) for p, c in zip(grid[-1], cells)]
        else:
            grid.append(cells)
    header, body = grid[0], grid[1:]
    md = ["| " + " | ".join(h or " " for h in header) + " |",
          "|" + "---|" * len(header)]
    md += ["| " + " | ".join(c or " " for c in row) + " |" for row in body]
    return chr(10).join(md), grid


# ----------------------------------------------------------------------------- page parsing
def _page_margin(lines: list[Line]) -> float:
    xs = [ln.x0 for ln in lines if ln.size >= BODY_MIN_SIZE and ln.x0 < 70]
    return min(xs) if xs else 46.8


def parse_document(pdf_path: str | Path, figures_dir: str | Path | None = None) -> list[Block]:
    """Read the whole book and return its blocks in reading order."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Cannot open the PDF at {pdf_path}: {e}") from e
    if doc.page_count == 0:
        raise RuntimeError(f"The PDF at {pdf_path} has no pages")
    if figures_dir:
        Path(figures_dir).mkdir(parents=True, exist_ok=True)
    HYPHENATED.clear()
    for pg in doc:
        HYPHENATED.update(w.lower() for w in re.findall(r"\b[A-Za-z]+-[A-Za-z]+\b", pg.get_text()))

    blocks: list[Block] = []
    chapter, section = "Front matter", "Title page"
    current: Block | None = None
    last_line: Line | None = None
    in_box = False

    def close():
        nonlocal current
        if current is not None and current.text.strip():
            _finish_text(current)
            blocks.append(current)
        current = None

    for pno in range(1, doc.page_count + 1):
        if pno in SKIP_PAGES:
            continue
        page = doc[pno - 1]
        lines = merge_equations(read_lines(page, pno))
        margin = _page_margin(lines)

        # 1) captions (first line bold "Figure x.y.z." / "Table x.y.z.", plus close continuation lines)
        captions = []
        for i, ln in enumerate(lines):
            m = CAPTION_RE.match(ln.text)
            if m and ln.bold and not ln.used:
                cap_lines = [ln]
                for nxt in lines[i + 1:]:
                    if nxt.used or nxt.size >= BODY_MIN_SIZE or CAPTION_RE.match(nxt.text):
                        break
                    if nxt.y0 - cap_lines[-1].y1 > CAPTION_GAP - 6:  # wrapped caption lines are ~3 pt apart
                        break
                    if abs(nxt.x0 - ln.x0) > 40 and abs((nxt.x0 + nxt.x1) / 2 - (ln.x0 + ln.x1) / 2) > 40:
                        break
                    cap_lines.append(nxt)
                for c in cap_lines:
                    c.used = True
                captions.append((m.group(1), m.group(2), cap_lines))

        # 2) tables: small-font lines below a table caption, until body text
        page_items: list[tuple[float, Block]] = []
        for kind, number, cap_lines in captions:
            if kind != "Table":
                continue
            top = cap_lines[-1].y1
            rows, prev_y1 = [], top
            for ln in lines:
                if ln.used or ln.y0 < top:
                    continue
                wide_body = ln.size >= BODY_MIN_SIZE and ln.x1 - ln.x0 > 250
                if (wide_body or ln.size >= HEADING_MIN_SIZE or CAPTION_RE.match(ln.text)
                        or re.match(r"(Worked Example|Key Idea|Definition)\b", ln.text)
                        or ln.y0 - prev_y1 > (30 if not rows else 16)):
                    break
                rows.append(ln)
                prev_y1 = max(prev_y1, ln.y1)
            for r in rows:
                r.used = True
            md, grid = table_to_markdown(rows)
            caption = _fix_hyphens(chr(10).join(c.text for c in cap_lines))
            page_items.append((cap_lines[0].y0, Block(
                "table", pno, section, chapter, f"{caption}\n{md}", label=f"Table {number}",
                caption=caption, extra={"rows": grid})))

        # 3) figures: everything drawn between the last body line above the caption and the caption
        for kind, number, cap_lines in captions:
            if kind != "Figure":
                continue
            cap_top = cap_lines[0].y0
            above_body = [ln.y1 for ln in lines if ln.y1 <= cap_top + 1 and ln.size >= BODY_MIN_SIZE and not ln.used]
            top = max(above_body + [HEADER_MAX_Y])
            fig_lines = [ln for ln in lines if not ln.used and ln.y0 >= top - 1 and ln.y1 <= cap_top + 1]
            for ln in fig_lines:
                ln.used = True
            # tighten the picture area to the vector drawings inside the band
            rects = [d["rect"] for d in page.get_drawings() if d["rect"].y0 >= top - 2 and d["rect"].y1 <= cap_top + 2]
            rects += [pymupdf.Rect(ln.x0, ln.y0, ln.x1, ln.y1) for ln in fig_lines]
            clip = pymupdf.Rect(36, top, page.rect.width - 36, cap_top)
            if rects:
                r = rects[0]
                for x in rects[1:]:
                    r |= x
                clip = pymupdf.Rect(max(r.x0 - 6, 20), max(r.y0 - 6, top - 2), min(r.x1 + 6, page.rect.width - 20), cap_top - 1)
            image_path = ""
            if figures_dir:
                image_path = str(Path(figures_dir) / f"figure_{number}.png")
                page.get_pixmap(clip=clip, dpi=170).save(image_path)
            words = _figure_words(fig_lines)
            caption = _fix_hyphens(chr(10).join(c.text for c in cap_lines))
            page_items.append((cap_top, Block(
                "figure", pno, section, chapter, caption, label=f"Figure {number}", caption=caption,
                extra={"figure_text": words, "image": image_path, "clip": [round(v, 1) for v in clip]})))

        # 4) body lines, in reading order, interleaved with this page's tables and figures
        body = [ln for ln in lines if not ln.used]
        stream: list[tuple[float, object]] = [(ln.y0, ln) for ln in body] + page_items
        stream.sort(key=lambda t: t[0])
        chapter_title_parts: list[str] = []
        pending_number = ""
        last_heading = None

        for _, item in stream:
            if isinstance(item, Block):
                close()
                item.section, item.chapter = section, chapter
                item.pages = [item.page]
                blocks.append(item)
                last_line, in_box = None, False
                continue
            ln: Line = item
            # chapter openings: a huge chapter number, then a ~25 pt title (one or two lines)
            if pno <= 2:
                if current is None or current.page != pno:
                    close()
                    chapter, section = "Front matter", ("Title page" if pno == 1 else "Preface")
                    current = Block("text", pno, section, chapter, "", pages=[pno])
                if ln.size < CHAPTER_TITLE_MIN_SIZE and ln.text != "Preface":
                    current.text += (chr(10) if current.text else "") + ln.text
                continue
            if ln.size >= CHAPTER_TITLE_MIN_SIZE:
                close()
                if ln.text.isdigit() or re.fullmatch(r"[A-Z]", ln.text):
                    chapter_title_parts = [ln.text]
                else:
                    chapter_title_parts.append(ln.text)
                    num = chapter_title_parts[0]
                    title = " ".join(chapter_title_parts[1:])
                    chapter = f"{'Appendix' if num.isalpha() else 'Chapter'} {num}: {title}"
                    section = chapter + " (introduction)"
                last_line, in_box = None, False
                continue
            if ln.size >= HEADING_MIN_SIZE:
                close()
                if re.fullmatch(r"(?:\d+|[A-Z])\.\d+", ln.text):
                    if last_heading is not None and last_heading.page == ln.page and abs(last_heading.y0 - ln.y0) < 6:
                        section = f"{ln.text} {section}"
                    else:
                        pending_number = ln.text
                    continue
                if pending_number:
                    ln.text, pending_number = f"{pending_number} {ln.text}", ""
                m = SECTION_RE.match(ln.text)
                if m:
                    section = ln.text
                elif ln.text.lower().startswith("exercises"):
                    section = f"Exercises ({chapter.split(':')[0]})"
                else:
                    section = ln.text
                last_heading = ln
                last_line, in_box = None, False
                continue

            indent = ln.x0 - margin > BOX_INDENT
            starts_bold = _starts_bold(ln)
            new_block = (
                current is None
                or starts_bold
                or indent != in_box
                or (not in_box and last_line is not None and ln.page == last_line.page
                    and ln.y0 - last_line.y1 > PARAGRAPH_GAP)
            )
            if hasattr(ln, "extra_eq") and current is not None and ln.page == current.page:
                new_block = False  # a display equation belongs to the sentence that introduces it
            if ln.text == "Chapter Summary":
                close()
                section = f"Chapter summary ({chapter.split(':')[0]})"
                current = Block("text", pno, section, chapter, ln.text + ":", pages=[pno])
                in_box, last_line = indent, ln
                continue
            if (not new_block and current is not None and pno not in current.pages and current.type == "text"
                    and not in_box and re.search(r"[.:?!]$", current.text.rstrip())):
                new_block = True  # an ordinary paragraph ends at a page break when a sentence ends there
            if new_block:
                close()
                current = Block("text", pno, section, chapter, "", pages=[pno])
                in_box = indent
            if pno not in current.pages:
                # a box or a sentence runs over the page break: remember where the new page starts
                current.pages.append(pno)
                current.extra.setdefault("breaks", []).append((pno, len(current.text) + 1))
            current.text += ("\n" if current.text else "") + ln.text
            if hasattr(ln, "extra_eq"):
                current.type = "formula"
                current.label = f"Equation {ln.extra_eq}"  # type: ignore[attr-defined]
            last_line = ln
    close()
    numbered = {}
    for b in blocks:
        m = SECTION_RE.match(b.section)
        if m and m.group(1) not in numbered:
            numbered[m.group(1)] = b.section
    for b in blocks:
        if b.label:
            num = ".".join(b.label.split()[-1].split(".")[:2])
            b.section = numbered.get(num, b.section)
    return blocks


def _finish_text(b: Block) -> None:
    """Clean a body block's text. If it runs over a page break, record where each page's text
    starts (extra["page_starts"] = [[page, character offset], ...]) so a fact can be cited on the
    page it is printed on, not only on the page where the block begins."""
    raw = b.text
    breaks = b.extra.pop("breaks", [])
    if not breaks:
        b.text = _fix_hyphens(raw.strip())
        b.extra["page_starts"] = [[b.page, 0]]
        return
    cuts = [0] + [off for _, off in breaks] + [len(raw)]
    pages = [b.pages[0]] + [pg for pg, _ in breaks]
    text, starts = "", []
    for pg, a, z in zip(pages, cuts, cuts[1:]):
        part = _fix_hyphens(raw[a:z].strip())
        if not part:
            continue
        if not text:
            text = part
        elif text.endswith("-") and part[:1].islower():
            text = join_wrapped(text, part)   # a word hyphenated over the page break
        else:
            text = text + " " + part
        starts.append([pg, len(text) - len(part)])
    b.text = text
    b.extra["page_starts"] = starts


def _starts_bold(ln: Line) -> bool:
    for s in ln.spans:
        if s["text"].strip():
            return "Bold" in s.get("font", "") and len(s["text"].strip()) > 1
    return False


def _fix_hyphens(text: str) -> str:
    # "hyper-\nparameters" -> "hyperparameters"; other line breaks become spaces
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    return re.sub(r"\s*\n\s*", " ", text)


def _figure_words(lines: list[Line]) -> str:
    """The words drawn inside a figure (labels, legends, node text), top-to-bottom."""
    keep = []
    for ln in sorted(lines, key=lambda l: (round(l.y0 / 4), l.x0)):
        t = ln.text
        if re.fullmatch(r"[−\-+]?\d+(\.\d+)?", t):
            continue  # bare axis tick numbers carry no meaning on their own
        keep.append(t)
    return "; ".join(keep)
