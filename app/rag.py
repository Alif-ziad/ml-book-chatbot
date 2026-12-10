"""Answer one question: retrieve excerpts, ask the model for a JSON answer, do the maths in Python."""
from __future__ import annotations

import json
import logging
import re
import time

from . import calculator
from .config import settings
from .llm import LLMError, complete_json
from .retrieval import Hit, Retriever

log = logging.getLogger("bookbot")

IDK = "I don't know. The book does not cover this."

SYSTEM_PROMPT = """You answer questions about one book, "Machine Learning Essentials", using ONLY the numbered excerpts you are given.

Rules:
1. Use only facts stated in the excerpts. Do not add outside knowledge, even if you know the answer.
   "in_book" is TRUE when the excerpts contain what is needed to answer: the facts, a table row, a figure description, or a formula, model or worked example that the question's numbers can be put into (then calculate, see rule 5). It is also TRUE when the excerpts contradict the question's premise (then correct it, see rule 2).
   "in_book" is FALSE only when the topic itself is missing from the excerpts (for example a method, tool, person or event they never mention).
2. If the question assumes something the excerpts contradict (a false premise), start the answer by saying so plainly, e.g. "No - the book says the opposite: ...", then give the correct fact. Also fill "true_instead" with what the book says IS true instead: if the question gives a property to the wrong method, name the method that has it (look at the other columns of a comparison table), e.g. "In Table 9.3.1 ... ; the book says a Gaussian mixture model gives soft assignments, not k-means." Fill "true_instead" the same way when the answer to a yes/no question is "no" and the excerpts name something else that does have the property. Otherwise leave it empty. Do NOT start with "No" when the question only asks for information.
3. Tables are given as Markdown. Read the right row and column exactly, and do not mix in cells from other rows. If several rows match, list all of them.
   When you repeat a number from the question (for example "a debt ratio of 0.5"), copy it exactly.
4. Figures are given as a caption plus a written description of the picture. For diagrams, follow the arrows or branches step by step and say which path you took.
5. Never do arithmetic in your head. For every number that has to be calculated, add an item to "calculations" with a short name and a plain arithmetic expression that uses only numbers and + - * / ** ( ) exp() log() sqrt(), for example {"name": "price", "expression": "40 + 2.1*70 - 1.5*5", "unit": "thousand dollars"}. In the answer, write the name in curly braces, e.g. "{price}", where the result should appear. Numbers copied directly from the book need no calculation.
6. Questions and exercises often refer to an example in the book by a short name ("the fraud model", "the house-price model", "the medical test"). Take any numbers the question does not give from that example in the excerpts, and say which numbers you took from it.
7. Keep the answer short and plain (normally 1 to 4 sentences). Mention the table or figure number when you used one.
8. "used" lists the numbers of the excerpts you actually relied on. Do not mention excerpt numbers in the answer text.

Reply with JSON only, in this shape:
{"in_book": true, "answer": "...", "true_instead": "", "calculations": [], "used": [1]}"""


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    parts = ["Excerpts from the book:"]
    for i, h in enumerate(hits, 1):
        parts.append(f"[{i}] ({h.chunk.header()})\n{h.chunk.text}")
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


_PLAIN = str.maketrans({"\u2010": "-", "\u2011": "-", "\u00a0": " ", "\u202f": " ", "\u2009": " ", "\u2007": " "})


def plain_text(s: str) -> str:
    """Some models write non-breaking hyphens and narrow spaces ("k\u2011NN", "\u22121\u202fto\u202f1"); use plain ones."""
    return s.translate(_PLAIN)


def _apply_calculations(answer: str, calcs: list) -> str:
    working = []
    for c in calcs or []:
        if not isinstance(c, dict):
            continue
        name = str(c.get("name", "")).strip() or f"result{len(working) + 1}"
        expr = str(c.get("expression", "")).strip()
        unit = str(c.get("unit", "") or "").strip()
        try:
            value = calculator.evaluate(expr)
            shown = calculator.fmt(value)
            if re.fullmatch(r"[\d.\s]+", calculator.normalise(expr)):  # a number copied from the book, not a calculation
                answer = answer.replace("{" + name + "}", shown)
                continue
            working.append(f"{name.replace('_', ' ')}: {calculator.pretty(expr)} = {shown}{(' ' + unit) if unit else ''}")
        except calculator.CalcError as e:
            shown = "[could not be calculated]"
            working.append(f"{name}: could not calculate '{expr}' ({e})")
        answer = answer.replace("{" + name + "}", shown)
    answer = re.sub(r"\{([A-Za-z_][\w ]*)\}", r"\1", answer)  # a placeholder with no calculation
    answer = re.sub(r"\s*\[(?:excerpt\s*)?\d+(?:\s*,\s*\d+)*\]", "", answer)  # excerpt numbers like [4]
    answer = re.sub(r"\s*\((?:see\s+)?excerpts?\s+[\d,\sand]+\)", "", answer)  # "(see excerpts 1 and 6)"
    if working:
        answer = answer.rstrip() + "\n\nWorking (calculated in Python): " + "; ".join(working) + "."
    return answer


def answer_question(question: str, retriever: Retriever) -> dict:
    t0 = time.perf_counter()
    hits = retriever.search(question, settings.top_k)
    best = max((h.dense for h in hits), default=0.0)
    if not hits or (best < settings.min_similarity and not any(h.forced for h in hits)):
        log.info("no relevant excerpt (best cosine %.3f): %s", best, question)
        return {"answer": IDK, "sources": []}

    data, usage = complete_json(SYSTEM_PROMPT, build_user_prompt(question, hits))
    in_book = data.get("in_book")
    answer = plain_text(str(data.get("answer") or "")).strip()
    if in_book is False or in_book in ("false", "no") or not answer:
        result = {"answer": IDK, "sources": []}
    else:
        used = []
        for u in data.get("used") or []:
            try:
                i = int(u)
            except (TypeError, ValueError):
                continue
            if 1 <= i <= len(hits) and i not in used:
                used.append(i)
        if not used:
            used = [1]
        sources, seen = [], set()
        for i in used:
            s = hits[i - 1].chunk.source()
            key = tuple(s.values())
            if key not in seen:
                seen.add(key)
                sources.append(s)
        extra = plain_text(str(data.get("true_instead") or "")).strip()
        new_words = set(re.findall(r"[a-z]{3,}", extra.lower())) - set(re.findall(r"[a-z]{3,}", answer.lower()))
        if extra and len(new_words) >= 2:  # only add it if it says something the answer does not
            answer = answer.rstrip() + " " + extra[0].upper() + extra[1:] + ("" if extra.endswith(".") else ".")
        result = {"answer": _apply_calculations(answer, data.get("calculations")), "sources": sources}

    usage["total_seconds"] = round(time.perf_counter() - t0, 2)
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
