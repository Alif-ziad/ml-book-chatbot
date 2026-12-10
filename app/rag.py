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
The answer to the question is "no". Name what the excerpts say DOES have the property the question asks about,
for example the other rows of a comparison table that have it. Use only the excerpts; if they name nothing, leave it empty.
Reply with JSON only: {"true_instead": "<one short sentence, or empty>"}"""

PLACEHOLDER = re.compile(r"\{([A-Za-z_][\w ]{0,39})\}")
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


def pick_pages(chunk, evidence_text: str, model_page: int | None = None) -> list[int]:
    """The page(s) of a chunk that the answer's facts come from.

    A chunk on one page: that page. A chunk that runs over a page break: the page whose text shares
    clearly the most words with the answer (at least twice as many as any other page). If no page is
    a clear winner, the page the model named, when it is one of the chunk's pages; otherwise every
    page with the top score. (Tests showed the model's own page choice is often wrong, and the word
    match is usually clear.)"""
    parts = chunk.page_parts()
    pages = [pg for pg, _ in parts]
    if len(parts) == 1:
        return [parts[0][0]]
    words = _content_words(evidence_text)
    scores = sorted(((len(words & _content_words(t)), pg) for pg, t in parts), reverse=True)
    (best, best_page), (second, _) = scores[0], scores[1]
    if best > 0 and best >= 2 * second:
        return [best_page]
    if model_page in pages:
        return [model_page]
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
    results, working = {}, []
    for c in calcs:
        name = c.name.strip()
        try:
            shown = calculator.fmt(calculator.evaluate(c.expression))
        except calculator.CalcError as e:
            raise BadReply(f"the calculation '{name}' = {c.expression} could not be done: {e}") from e
        results[name] = shown
        if not re.fullmatch(r"[\d.\s]+", calculator.normalise(c.expression)):  # not just a number copied from the book
            unit = c.unit.strip()
            working.append(f"{name.replace('_', ' ')}: {calculator.pretty(c.expression)} = {shown}{(' ' + unit) if unit else ''}")

    def fill(m: re.Match) -> str:
        name = m.group(1).strip()
        if name not in results:
            raise BadReply(f"the answer uses {{{name}}} but there is no calculation named '{name}'")
        return results[name]

    answer = PLACEHOLDER.sub(fill, answer)
    answer = re.sub(r"\s*\[(?:excerpt\s*)?\d+(?:\s*,\s*\d+)*\]", "", answer)            # excerpt numbers like [4]
    answer = re.sub(r"\s*\((?:see\s+)?excerpts?\s+[\d,\sand]+\)", "", answer)            # "(see excerpts 1 and 6)"
    if working:
        answer = answer.rstrip() + "\n\nWorking (calculated in Python): " + "; ".join(working) + "."
    return answer


def _needs_alternative(reply: Reply, hits: list[Hit]) -> bool:
    """A "no" answer that cites a table but names nothing that does have the property
    (e.g. "Does ridge set weights to zero?" - "No." - without "lasso does")."""
    if not reply.in_book or reply.true_instead.strip() or not re.match(r"\s*no\b", reply.answer, re.I):
        return False
    ids = [u if isinstance(u, int) else u.excerpt for u in reply.used]
    return any(1 <= i <= len(hits) and hits[i - 1].chunk.type == "table" for i in ids)


def _ask_alternative(prompt: str, answer: str) -> str:
    """One short extra call; any failure just means nothing is added."""
    try:
        data, _ = complete_json(FOLLOW_UP_PROMPT, f"{prompt}\n\nAnswer given: {answer}")
        value = data.get("true_instead") if isinstance(data, dict) else None
        return value.strip() if isinstance(value, str) else ""
    except LLMError as e:
        log.info("follow-up for the alternative failed: %s", e)
        return ""


def _supported(statement: str, hits_used: list[Hit]) -> bool:
    """Most content words of an added sentence must appear in the excerpts the model cited."""
    words = _content_words(statement)
    if not words:
        return False
    evidence = " ".join(h.chunk.text.lower() for h in hits_used)
    found = sum(1 for w in words if w[:5] in evidence)
    return found / len(words) >= 0.6


def _build_answer(reply: Reply, hits: list[Hit]) -> dict:
    if not reply.in_book:
        return {"answer": IDK, "sources": []}
    answer = plain_text(reply.answer).strip()

    used: list[tuple[int, int | None]] = []
    for u in reply.used:
        i, pg = (u, None) if isinstance(u, int) else (u.excerpt, u.page)
        if 1 <= i <= len(hits) and (i, pg) not in used:
            used.append((i, pg))
    hits_used = [hits[i - 1] for i in dict.fromkeys(i for i, _ in used)]

    extra = plain_text(reply.true_instead).strip()
    if extra:
        new_words = _content_words(extra) - _content_words(answer)
        if len(new_words) >= 2 and _supported(extra, hits_used):  # says something new, and the cited excerpts back it
            answer = answer.rstrip() + " " + extra[0].upper() + extra[1:] + ("" if extra.endswith(".") else ".")
        elif len(new_words) >= 2:
            log.info("true_instead dropped: not supported by the cited excerpts: %s", extra)

    answer = _calculate(answer, reply.calculations)

    sources, seen = [], set()
    evidence_text = answer + " " + extra
    for i, pg in used:
        chunk = hits[i - 1].chunk
        for page in pick_pages(chunk, evidence_text, pg):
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
            data, usage = complete_json(SYSTEM_PROMPT, user)
            reply = _check_reply(data, hits)
            if _needs_alternative(reply, hits):
                reply.true_instead = _ask_alternative(prompt, reply.answer)
                usage = dict(usage or {}, follow_up=True)
            result = _build_answer(reply, hits)
            break
        except (BadReply, LLMReplyError) as e:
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
