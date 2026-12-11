"""Answer one question: retrieve excerpts, ask the model for a JSON answer, check it, do the maths in Python.

The model's reply is checked before anything is shown:
- it must match the Reply schema below (in_book is a real true/false, used is a list of excerpt numbers, ...);
- an answer from the book must cite at least one excerpt that was actually given to the model;
- every {placeholder} in the answer must have a calculation, and every calculation must succeed in Python.
If a reply fails a check, the model is asked once more with the reason. If it fails again, the
question gets a clear error (HTTP 503) instead of an unchecked answer.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Union

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError, field_validator

from . import calculator
from .config import settings
from .llm import LLMError, LLMReplyError, complete_json
from .retrieval import Hit, Retriever

log = logging.getLogger("bookbot")

IDK = "I don't know. The book does not cover this."

SYSTEM_PROMPT = """You answer questions about one book, "Machine Learning Essentials", using ONLY the numbered excerpts you are given.

Rules:
1. Use only facts stated in the excerpts. Do not add outside knowledge, even if you know the answer.
   "in_book" is TRUE when the excerpts contain what is needed to answer: the facts, a table row, a figure description, or a formula, model or worked example that the question's numbers can be put into (then calculate, see rule 5). A "what if" question that changes numbers in a book example (another size, rate, threshold or count) is answered by calculating with the example's method: in_book is TRUE. It is also TRUE when the excerpts contradict the question's premise (then correct it, see rule 2).
   "in_book" is FALSE when the topic is missing from the excerpts, AND ALSO when the topic is there but the specific fact asked for is not stated and cannot be calculated from them (for example a default setting of a software library, the random seed used to draw a figure, a person, a date, or a number the book never gives). Never guess such a detail.
2. If the question assumes something the excerpts contradict (a false premise), start the answer by saying so plainly, e.g. "No - the book says the opposite: ...", then give the correct fact. Also fill "true_instead" with what the book says IS true instead: if the question gives a property to the wrong method, name the method that has it (look at the other rows and columns of a comparison table), e.g. "The book says a Gaussian mixture model gives soft assignments, not k-means." Fill "true_instead" the same way when the answer to a yes/no question is "no" and the excerpts name something else that does have the property. Otherwise leave it empty. Do NOT start with "No" when the question only asks for information.
3. Tables are given as Markdown. Read the right row and column exactly, and do not mix in cells from other rows. If several rows match, list all of them.
   When you repeat a number from the question (for example "a debt ratio of 0.5"), copy it exactly.
4. Figures are given as a caption plus a written description of the picture. For diagrams, follow the arrows or branches step by step and say which path you took. At a threshold, use the exact condition written in the figure: "above 0.45" means strictly greater than 0.45, so a value of exactly 0.45 is NOT above it (the same for "above 40k" and exactly 40k).
5. Never do arithmetic in your head. For every number that has to be calculated, add an item to "calculations" with a short name (letters, digits, underscores) and a plain arithmetic expression that uses only numbers, + - * / ** ( ) and the one-argument functions exp() log() sqrt() abs(), for example {"name": "price", "expression": "40 + 2.1*70 - 1.5*5", "unit": "thousand dollars"}. Do not use round(), min(), max() or any other function: results are rounded automatically. In the answer, write the name in curly braces, e.g. "{price}", where the result should appear. Use curly braces for nothing else. Numbers copied directly from the book need no calculation.
   When the book's model gives money in thousands of dollars, give the result both ways: "{price} thousand dollars (${price_usd})", with price_usd = the same expression times 1000.
6. Questions and exercises often refer to an example in the book by a short name ("the fraud model", "the house-price model", "the medical test"). Before writing an expression, find in that example every number the formula needs (for example recall needs the number of actual positives, which the fraud example gives). A question that changes one part of an example (a new threshold, a new number flagged) keeps the example's other numbers unless it changes them. Say in the answer which numbers you took from the example.
7. Keep the answer short and plain (normally 1 to 4 sentences). Mention the table or figure number when you used one. Do not mention excerpt numbers in the answer text.
8. "used" lists the excerpts you actually relied on, as objects {"excerpt": n, "page": p}, where p is the PDF page the fact you used is printed on. Most excerpts are on one page (shown in their header); an excerpt that runs over a page break contains a marker "[PDF page N starts here]", and text after that marker is on page N. If you used facts from both pages, list the excerpt twice, once per page.

Reply with JSON only, in this shape:
{"in_book": true, "answer": "...", "true_instead": "", "calculations": [], "used": [{"excerpt": 1, "page": 12}]}"""

FOLLOW_UP_PROMPT = """You check one answer about the book "Machine Learning Essentials", using ONLY the numbered excerpts.
The answer to the question is "no". Find what the excerpts say DOES have the property the question asks about,
for example another row or column of a comparison table that has it. Write ONE full sentence that names it AND
states the property, in the words of the excerpts, for example "A Gaussian mixture model gives soft assignments."
A bare name is not enough. Use only the excerpts; if they name nothing that has the property, leave it empty.
Reply with JSON only: {"true_instead": "<one full sentence, or empty>"}"""

PLACEHOLDER = re.compile(r"\{([A-Za-z_][\w ]{0,39})\}")
# braces left after the placeholders are filled, that look like a (mistyped) name: "{price-usd}".
# Set notation such as "{0, 1}" or "{spam, ham}" (a digit first, or a comma) is left alone.
LEFTOVER = re.compile(r"\{\s*[A-Za-z_][^{},\n]{0,40}\}")
NEGATION = re.compile(r"\b(?:no|not|never|cannot|none|neither|nor|rarely|seldom|hardly)\b|n't\b", re.I)
NEGATIVE_CELL = re.compile(r"^(?:no|none|never|not\b.*|-|—|–)$", re.I)
# a contrast that only names the other method: "Unlike ridge, ...", "..., not ridge, ...", "... zero, not ridge."
_CONTRAST = [re.compile(r"^\s*(?:unlike|rather than|instead of)\s+[^,.;]{1,40},", re.I),
             re.compile(r",\s*(?:but\s+)?not\s+[^,.;]{1,40},", re.I),
             re.compile(r"(?:,\s*(?:but\s+)?not|\s+rather than|\s+unlike|\s+instead of)\s+[^,.;]{1,40}?[.!]?\s*$", re.I)]
CONTENT_WORD = re.compile(r"[a-z][a-z\-]{3,}")
_COMMON = set("""that this with from have does into they them their than then when what which while where there
these those about also only more most some such very each other answer book says said question excerpt
excerpts table figure page instead true false""".split())


# ----------------------------------------------------------------------------- the model's reply
class Calculation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z_][\w ]*$")
    expression: str = Field(min_length=1, max_length=300)
    unit: str = ""

    @field_validator("unit", mode="before")
    @classmethod
    def _unit(cls, v):
        return "" if v is None else v


class UsedExcerpt(BaseModel):
    model_config = ConfigDict(extra="ignore")
    excerpt: StrictInt
    page: Union[StrictInt, None] = None


class Reply(BaseModel):
    model_config = ConfigDict(extra="ignore")
    in_book: StrictBool
    answer: str = ""
    true_instead: str = ""
    calculations: list[Calculation] = []
    used: list[Union[StrictInt, UsedExcerpt]] = []

    @field_validator("answer", "true_instead", mode="before")
    @classmethod
    def _text(cls, v):
        return "" if v is None else v


class BadReply(Exception):
    """The model's reply is not usable; the message says why (it is sent back to the model once)."""


# ----------------------------------------------------------------------------- prompt
def build_user_prompt(question: str, hits: list[Hit]) -> str:
    parts = ["Excerpts from the book:"]
    for i, h in enumerate(hits, 1):
        parts.append(f"[{i}] ({h.chunk.header()})\n{h.chunk.text_with_pages()}")
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


_PLAIN = str.maketrans({"‐": "-", "‑": "-", " ": " ", " ": " ", " ": " ", " ": " "})


def plain_text(s: str) -> str:
    """Some models write non-breaking hyphens and narrow spaces ("k‑NN", "−1 to 1"); use plain ones."""
    return s.translate(_PLAIN)


# ----------------------------------------------------------------------------- checks
def _content_words(text: str) -> set[str]:
    return {w for w in CONTENT_WORD.findall(text.lower()) if w not in _COMMON}


def _stem(word: str) -> str:
    """Drop a plural or verb "s" ("sets" -> "set", "weights" -> "weight"), so a change of form is not news."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _new_words(sentence: str, answer: str) -> set[str]:
    """Content words of the sentence whose stem is not in the answer (short words of the answer count too)."""
    said = {_stem(w) for w in re.findall(r"[a-z][a-z\-]+", answer.lower())}
    return {w for w in _content_words(sentence) if _stem(w) not in said}


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def pick_pages(chunk, evidence_text: str, model_pages=()) -> list[int]:
    """The page(s) of a chunk that the answer's facts come from.

    A chunk on one page: that page. A chunk that runs over a page break:
    - the main page is the one whose text shares clearly the most words with the whole answer (at least
      twice as many as any other page). Tests showed the model's own page choice is often wrong, and
      this word match is usually clear;
    - a second page the model also named is kept when one sentence of the answer uses words that are
      printed only on that page (an answer with facts from both pages cites both);
    - with no clear winner: the page(s) the model named, if they are the chunk's pages; otherwise
      every page with the top score."""
    parts = chunk.page_parts()
    pages = [pg for pg, _ in parts]
    if len(parts) == 1:
        return [parts[0][0]]
    if isinstance(model_pages, int):
        model_pages = [model_pages]
    named = sorted({p for p in (model_pages or ()) if p in pages})
    page_words = {pg: _content_words(t) for pg, t in parts}
    words = _content_words(evidence_text)
    scores = sorted(((len(words & w), pg) for pg, w in page_words.items()), reverse=True)
    (best, best_page), (second, _) = scores[0], scores[1]
    if best > 0 and best >= 2 * second:
        chosen = {best_page}
        for sentence in _sentences(evidence_text):
            s = _content_words(sentence)
            only = {pg: len(s & (w - set().union(*(v for q, v in page_words.items() if q != pg))))
                    for pg, w in page_words.items()}
            for pg in named:
                if only[pg] >= 1 and all(only[pg] > n for q, n in only.items() if q != pg):
                    chosen.add(pg)
        return sorted(chosen)
    if named:
        return named
    if best == 0:
        return [chunk.page]
    return sorted(pg for sc, pg in scores if sc == best)


def _check_reply(data, hits: list[Hit]) -> Reply:
    try:
        reply = Reply.model_validate(data)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(x) for x in first.get("loc", ()))
        raise BadReply(f"the JSON does not have the required shape ({where}: {first.get('msg')})") from e
    if reply.in_book:
        if not reply.answer.strip():
            raise BadReply("in_book is true but the answer is empty")
        valid = [u for u in reply.used if 1 <= (u if isinstance(u, int) else u.excerpt) <= len(hits)]
        if not valid:
            raise BadReply(f"an answer from the book must list the excerpts it used in 'used' "
                           f"(numbers 1 to {len(hits)}); got {[u if isinstance(u, int) else u.excerpt for u in reply.used]}")
    return reply


def _calculate(answer: str, calcs: list[Calculation]) -> str:
    """Do every calculation in Python and put the results into the answer. Any failure is a BadReply:
    a number the model wrote itself is never shown in place of a failed calculation."""
    results, working, earlier = {}, [], {}
    for c in calcs:
        name = c.name.strip()
        # The model sometimes uses an earlier calculation's name ("pred_usd" = pred * 1000; Groq, 11 Dec). Its
        # expression is put in its place in brackets, so every number is still written out and computed here.
        expression = c.expression
        for prev, prev_expr in earlier.items():
            expression = re.sub(rf"(?<![\w.]){re.escape(prev)}(?![\w(])", lambda _: f"({prev_expr})", expression)
        try:
            shown = calculator.fmt(calculator.evaluate(expression))
        except calculator.CalcError as e:
            raise BadReply(f"the calculation '{name}' = {c.expression} could not be done: {e}") from e
        results[name] = shown
        if re.fullmatch(r"[A-Za-z_]\w*", name) and name not in calculator._FUNCS and name not in calculator._CONSTS:
            earlier[name] = expression
        if not re.fullmatch(r"[\d.\s]+", calculator.normalise(expression)):  # not just a number copied from the book
            unit = c.unit.strip()
            working.append(f"{name.replace('_', ' ')}: {calculator.pretty(expression)} = {shown}{(' ' + unit) if unit else ''}")

    def fill(m: re.Match) -> str:
        name = m.group(1).strip()
        if name not in results:
            raise BadReply(f"the answer uses {{{name}}} but there is no calculation named '{name}'")
        return results[name]

    answer = PLACEHOLDER.sub(fill, answer)
    left = LEFTOVER.search(answer)
    if left:
        raise BadReply(f"the answer contains {left.group(0)}, which is not a calculation placeholder "
                       "(names use only letters, digits and underscores; braces are for calculations only)")
    if working:
        answer = answer.rstrip() + "\n\nWorking (calculated in Python): " + "; ".join(working) + "."
    return answer


def _strip_excerpt_numbers(answer: str, n_excerpts: int) -> str:
    """Remove excerpt numbers the model wrote although the prompt says not to: "[4]", "[excerpt 2, 5]",
    "(see excerpts 1 and 6)". A bracket goes only when every number in it is a real excerpt number
    (1 to n_excerpts), so an interval such as "[0, 1]" stays in the answer."""
    def drop(m: re.Match) -> str:
        return "" if all(1 <= int(x) <= n_excerpts for x in re.findall(r"\d+", m.group(0))) else m.group(0)

    answer = re.sub(r"\s*\[(?:excerpts?\s*)?\d+(?:\s*,\s*\d+)*\]", drop, answer)
    return re.sub(r"\s*\((?:see\s+)?excerpts?\s+[\d,\sand]+\)", "", answer)


def _needs_alternative(reply: Reply, hits: list[Hit]) -> bool:
    """A "no" answer that cites a table but names nothing that does have the property
    (e.g. "Does ridge set weights to zero?" - "No." - without "lasso does")."""
    if not reply.in_book or reply.true_instead.strip() or not re.match(r"\s*no\b", reply.answer, re.I):
        return False
    ids = [u if isinstance(u, int) else u.excerpt for u in reply.used]
    return any(1 <= i <= len(hits) and hits[i - 1].chunk.type == "table" for i in ids)


def _ask_alternative(prompt: str, answer: str) -> tuple[str, dict]:
    """One short extra call; any failure just means nothing is added."""
    try:
        data, usage = complete_json(FOLLOW_UP_PROMPT, f"{prompt}\n\nAnswer given: {answer}")
        value = data.get("true_instead") if isinstance(data, dict) else None
        return (value.strip() if isinstance(value, str) else ""), usage
    except LLMError as e:
        log.info("follow-up for the alternative failed: %s", e)
        return "", dict(getattr(e, "usage", None) or {})  # a reply that was not JSON still used tokens


def _add_usage(total: dict, usage: dict | None) -> dict:
    """Token counts add up over every model call for the question (repairs and the follow-up too);
    the other fields (provider, model) come from the latest call."""
    usage = dict(usage or {})
    for k in ("input_tokens", "output_tokens"):
        a, b = total.get(k), usage.get(k)
        usage[k] = (a or 0) + (b or 0) if isinstance(a, int) or isinstance(b, int) else None
    usage["model_calls"] = total.get("model_calls", 0) + 1
    usage.pop("seconds", None)
    return usage


def _table_cells(chunk) -> list[tuple[str, str, str]]:
    """(row label, column heading, cell) for every cell of a table chunk's Markdown table."""
    rows = [[c.strip() for c in line.strip().strip("|").split("|")]
            for line in chunk.text.splitlines() if line.strip().startswith("|")]
    rows = [r for r in rows if not all(re.fullmatch(r":?-*:?", c) for c in r)]  # the |---| line
    if len(rows) < 2:
        return []
    head = rows[0]
    return [(r[0], head[j], r[j]) for r in rows[1:] for j in range(1, min(len(r), len(head)))]


def _names(label: str, text: str) -> float:
    """How fully the text names this row or column label: the share of its content words it uses
    (0 when that is less than half)."""
    words = _content_words(label)
    share = sum(w[:5] in text for w in words) / len(words) if words else 0.0
    return share if share >= 0.5 else 0.0


def _cell_fits(cell: str, text: str, negated: bool) -> bool | None:
    """True/False: the cell supports/contradicts the sentence; None: the cell cannot decide."""
    if NEGATIVE_CELL.match(cell):            # "no", "none": only a sentence that says "not" fits
        return negated
    if re.fullmatch(r"yes\.?", cell.strip(), re.I):
        return not negated
    if negated:                              # "does not scale well" against "slow": not decidable here
        return None
    words = [w for w in re.findall(r"[a-z0-9]+", cell.lower()) if w not in {"of", "the", "and", "a", "an", "to", "in", "on"}]
    if not words:
        return None
    return sum(w[:5] in text for w in words) * 2 >= len(words)


def _table_agrees(statement: str, tables: list) -> bool | None:
    """Does a sentence about a table keep each property with the right row and column?

    The cells whose row label and column heading the sentence names are looked up. "Ordinary least
    squares sets weights exactly to zero" names the cell (Sets weights exactly to zero, Ordinary least
    squares) = "no" and does not say "not", so it contradicts the table. A cell with words ("sum of
    absolute values") fits only when the sentence uses those words. Only the most fully named cells
    count, so "Lasso and ridge set weights exactly to zero" is judged on both its cells and the ridge
    cell contradicts it. True: those cells fit; False: one of them contradicts the sentence; None: the
    sentence names no row and column together, or the cells cannot decide. A false-premise opener
    ("No - the book says the opposite:") and a contrast that only names the other method
    ("..., not ridge") are left out first; clauses joined by "whereas", "while", "but" or ";" are
    judged one by one, and "rarely" counts as "not"."""
    main = re.sub(r"^\s*no\b[^:]{0,40}:\s*|^\s*no[,.;!]\s*", "", statement, flags=re.I)
    clauses = [c for c in re.split(r"\s*;\s*|,?\s*\b(?:whereas|while|but|although)\b\s*", main) if c.strip()]
    verdicts = [_clause_agrees(c, tables) for c in clauses]  # "ridge rarely does X, whereas lasso does X"
    if False in verdicts:
        return False
    return True if True in verdicts else None


def _clause_agrees(main: str, tables: list) -> bool | None:
    for pattern in _CONTRAST:
        main = pattern.sub(" ", main)
    text, negated = main.lower(), bool(NEGATION.search(main))
    named = []
    for t in tables:
        for r, c, cell in _table_cells(t):
            fr, fc = _names(r, text), _names(c, text)
            if fr and fc:
                named.append((fr + fc, cell))
    if not named:
        return None
    top = max(s for s, _ in named)
    verdicts = [_cell_fits(cell, text, negated) for s, cell in named if s == top]
    if False in verdicts:
        return False
    return True if True in verdicts else None


def _supported(statement: str, hits_used: list[Hit]) -> bool:
    """An added sentence is kept only if most of its content words appear in the excerpts the model
    cited and, for a cited table, it does not pair a property with the wrong row or column. This is
    a word-level check, not proof that the sentence is true."""
    words = _content_words(statement)
    if not words:
        return False
    evidence = " ".join(h.chunk.text.lower() for h in hits_used)
    found = sum(1 for w in words if w[:5] in evidence)
    if found / len(words) < 0.6:
        return False
    tables = [h.chunk for h in hits_used if h.chunk.type == "table"]
    return _table_agrees(statement, tables) is not False


def _backing_excerpt(statement: str, hits: list[Hit], cited: dict) -> int | None:
    """The number of one excerpt the answer did not cite that, together with the cited ones, backs an added
    sentence; it is then cited too. The live run of 11 Dec (Groq, ed1a239): the answer cited Table 3.5.1 and
    the p. 17 text, and the true sentence "Lasso regression sets weights exactly to zero ... tends to drive
    many weights to exactly zero" quoted the p. 18 lasso paragraph, which the model was shown but did not
    cite, so it was dropped. Only one more excerpt is allowed, and the sentence must not contradict any
    table the model was shown, cited or not."""
    tables = [h.chunk for h in hits if h.chunk.type == "table"]
    if _table_agrees(statement, tables) is False:
        return None
    cited_hits = [hits[i - 1] for i in cited]
    words = _content_words(statement)
    best, best_found = None, 0
    for i, h in enumerate(hits, 1):
        if i in cited or not _supported(statement, cited_hits + [h]):
            continue
        found = sum(1 for w in words if w[:5] in h.chunk.text.lower())
        if found > best_found:
            best, best_found = i, found
    return best


def _build_answer(reply: Reply, hits: list[Hit]) -> dict:
    if not reply.in_book:
        return {"answer": IDK, "sources": []}
    answer = plain_text(reply.answer).strip()

    named: dict[int, list[int]] = {}  # excerpt number -> pages the model named for it
    for u in reply.used:
        i, pg = (u, None) if isinstance(u, int) else (u.excerpt, u.page)
        if 1 <= i <= len(hits):
            named.setdefault(i, [])
            if pg is not None and pg not in named[i]:
                named[i].append(pg)
    hits_used = [hits[i - 1] for i in named]

    extra = plain_text(reply.true_instead).strip()
    if extra:
        words = _content_words(extra)
        # added when it is a full sentence (not a bare name such as "Lasso"), says at least one thing the answer
        # does not (one new word is enough: "Lasso sets weights exactly to zero." after an answer that already
        # says "rarely sets any weight exactly to zero"; "sets" after "set" is not new), and the cited excerpts back it,
        # or the cited ones plus one more excerpt the model was shown, which is then cited as well
        backer = None
        if len(words) < 3 or not _new_words(extra, answer):
            log.info("true_instead not added (a bare name, or nothing new): %s", extra)
        elif _supported(extra, hits_used) or (backer := _backing_excerpt(extra, hits, named)):
            answer = answer.rstrip() + " " + extra[0].upper() + extra[1:] + ("" if extra.endswith(".") else ".")
            if backer:
                named[backer] = []
                log.info("true_instead added; excerpt %d, which the answer did not cite, backs it and is cited", backer)
        else:
            log.info("true_instead dropped: not supported by the excerpts: %s", extra)

    answer = _calculate(_strip_excerpt_numbers(answer, len(hits)), reply.calculations)

    sources, seen = [], set()
    evidence_text = answer + " " + extra
    for i, pages in named.items():
        chunk = hits[i - 1].chunk
        for page in pick_pages(chunk, evidence_text, pages):
            s = chunk.source(page)
            key = tuple(s.values())
            if key not in seen:
                seen.add(key)
                sources.append(s)
    return {"answer": answer, "sources": sources}


# ----------------------------------------------------------------------------- main entry
def answer_question(question: str, retriever: Retriever) -> dict:
    t0 = time.perf_counter()
    hits = retriever.search(question, settings.top_k)
    best = max((h.dense for h in hits), default=0.0)
    if not hits or (best < settings.min_similarity and not any(h.forced for h in hits)):
        log.info("no relevant excerpt (best cosine %.3f): %s", best, question)
        return {"answer": IDK, "sources": []}

    prompt = build_user_prompt(question, hits)
    usage: dict = {}
    problem = ""
    for attempt in range(2):  # the first reply, and at most one corrected reply
        user = prompt if not problem else (
            f"{prompt}\n\nYour previous reply could not be used: {problem}. "
            "Reply again with corrected JSON in the required shape.")
        try:
            data, call_usage = complete_json(SYSTEM_PROMPT, user)
            usage = _add_usage(usage, call_usage)
            reply = _check_reply(data, hits)
            if _needs_alternative(reply, hits):
                reply.true_instead, follow_usage = _ask_alternative(prompt, reply.answer)
                usage = dict(_add_usage(usage, follow_usage) if follow_usage else usage, follow_up=True)
            result = _build_answer(reply, hits)
            break
        except (BadReply, LLMReplyError) as e:
            if isinstance(e, LLMReplyError):  # the model answered, but not with JSON: its tokens still count
                usage = _add_usage(usage, e.usage)
            problem = str(e)
            log.warning("unusable model reply (attempt %d): %s", attempt + 1, problem)
    else:
        raise LLMError(f"The language model's answer could not be checked ({problem}). Please try again.")

    usage = dict(usage or {})
    usage["total_seconds"] = round(time.perf_counter() - t0, 2)
    usage["attempts"] = attempt + 1
    _record_usage(question, usage)
    return result


def _record_usage(question: str, usage: dict) -> None:
    """Append one line per question to data/processed/usage.jsonl (speed and token counts)."""
    try:
        settings.processed_dir.mkdir(parents=True, exist_ok=True)
        with open(settings.processed_dir / "usage.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "question": question[:200], **usage}) + "\n")
    except OSError:
        pass
    log.info("answered in %ss (%s tokens in, %s out)", usage.get("total_seconds"),
             usage.get("input_tokens"), usage.get("output_tokens"))


__all__ = ["answer_question", "LLMError", "IDK"]
