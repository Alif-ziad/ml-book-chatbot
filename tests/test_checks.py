"""Regression tests for the fixes of 10-11 December 2026 (page citations, calculator failures,
model-reply validation, index cache, evaluator). No API key is needed: the model is faked.

Run:  python -m pytest -q
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import calculator  # noqa: E402
from app.config import settings  # noqa: E402

needs_book = pytest.mark.skipif(not settings.book_path.exists(), reason="book PDF not in data/")


# ----------------------------------------------------------------------------- calculator
@pytest.mark.parametrize("expr, value", [
    ("40 + 2.1*70 - 1.5*5", 179.5), ("1/(1+exp(-2))", 0.880797), ("95/300", 0.316667), ("95/100", 0.95),
    ("10,000 * 0.01", 100), ("(40 + 2.1*70 - 1.5*5) * 1000", 179500),
    ("25%", 0.25), ("25% * 80", 20), ("1.5%", 0.015), ("5 % 3", 2)])
def test_calculator_good_expressions(expr, value):
    assert calculator.evaluate(expr) == pytest.approx(value, rel=1e-5)


@pytest.mark.parametrize("bad", ["sqrt(-1)", "log(0)", "1/0", "exp(1000)", "1e309", "(-1)**0.5", "10.0**100 * 1e300",
                                 "99999**99", "(10**100)**100",
                                 # nested powers: in whole numbers these ran for minutes and needed gigabytes
                                 "(((10**100)**100)**100)**100", "((((10**100)**100)**100)**100)**100",
                                 "round(1.234,2)", "max(1,2)", "min(1, 2)", "sqrt(4, 2)", "True + 1", "1,2"])
def test_calculator_failures_are_calc_errors(bad):
    with pytest.raises(calculator.CalcError):
        calculator.evaluate(bad)


def test_unavailable_function_error_says_what_is_allowed():
    with pytest.raises(calculator.CalcError, match="use only exp, log, sqrt and abs"):
        calculator.evaluate("round(0.2794, 2)")
    with pytest.raises(calculator.CalcError, match="write the numbers themselves"):
        calculator.evaluate("ill * 0.95")


def test_money_is_formatted_with_commas():
    assert calculator.fmt(179500.0) == "179,500"
    with pytest.raises(calculator.CalcError):
        calculator.fmt(float("inf"))


def test_whole_numbers_are_shown_whole():
    shown = lambda e: calculator.fmt(calculator.evaluate(e))
    assert (shown("235 - 220"), shown("5 % 3"), shown("(40 + 2.1*70 - 1.5*5) * 1000"), shown("9 * 11")) == \
        ("15", "2", "179,500", "99")


def test_small_results_are_not_shown_as_zero():
    assert calculator.fmt(0.00001) == "0.00001"
    assert calculator.fmt(0.0000123456) == "0.00001235"
    assert calculator.fmt(-0.00002) == "-0.00002"
    assert (calculator.fmt(0.0095), calculator.fmt(0.316666), calculator.fmt(0.2794)) == ("0.0095", "0.3167", "0.2794")
    # below 0.000001: scientific notation, never 0 (the fourth Codex audit: 1e-10 and the sigmoid at -25 showed 0)
    assert (calculator.fmt(1e-10), calculator.fmt(-1e-10), calculator.fmt(1e-300)) == ("1e-10", "-1e-10", "1e-300")
    assert calculator.fmt(calculator.evaluate("1/(1+exp(25))")) == "1.389e-11"
    assert calculator.fmt(calculator.evaluate("1.0000001 - 1")) == "1e-7"


def test_numbers_are_used_as_written_and_no_result_is_changed_afterwards():
    """Codex's audit of f30b8f2: the rule that set a tiny sum or difference to 0 (to hide float noise) also
    erased real differences; (1099511627776.5 - 1099511627776)*1000 gave 0. Decimal arithmetic needs no such rule."""
    assert (calculator.fmt(0.0), calculator.fmt(-0.0)) == ("0", "0")
    assert calculator.evaluate("(1099511627776.5 - 1099511627776)*1000") == 500
    assert calculator.evaluate("((2**20 + 2**(-20)) - 2**20)*2**20") == 1
    assert calculator.evaluate("1099511627776.5 - 1*1099511627776") == 0.5
    assert calculator.evaluate("0.1 + 0.2 - 0.3") == 0.0       # 0.1 is read as 0.1, so this is exact, not cleaned up
    assert 0 < abs(calculator.evaluate("1/3*3 - 1")) <= 1e-49   # a rounded step keeps its 50-digit rounding


@pytest.mark.parametrize("expr", ["(0.10000000000000001 - 0.1)*10**17", "(9007199254740992.1 - 9007199254740992)*10",
                                  "(1099511627776.0001 - 1099511627776)*10000"])
def test_the_digits_are_taken_as_written_not_from_the_float_the_parser_made(expr):
    """Codex's audit of 1eddc8d: Python's parser had already rounded 0.10000000000000001 to the float 0.1,
    so these gave 0. The digits now come from the expression text."""
    assert calculator.evaluate(expr) == 1
    assert calculator.fmt(calculator.evaluate("220 - (40 + 2.1*100 - 1.5*20)")) == "0"
    assert calculator.fmt(calculator.evaluate("0.5 - 0.5 + 1e-10")) == "1e-10"
    assert calculator.fmt(calculator.evaluate("1/(1+exp(25)) - 0")) == "1.389e-11"


# ----------------------------------------------------------------------------- API with a scripted fake model
@pytest.fixture()
def api(monkeypatch):
    """api(replies) -> TestClient whose model returns the given replies in turn (a callable gets the prompt)."""
    from fastapi.testclient import TestClient

    from app import main, rag

    retriever = None
    if settings.book_path.exists():
        from app.retrieval import Retriever
        retriever = Retriever.load_or_build()
    calls = []

    def make(*replies):
        queue = list(replies)

        def fake(system, user):
            calls.append(user)
            r = queue.pop(0) if len(queue) > 1 else queue[0]
            r = r(user) if callable(r) else r
            if isinstance(r, Exception):
                raise r
            return r, {}

        monkeypatch.setattr(rag, "complete_json", fake)
        return TestClient(main.app)

    monkeypatch.setattr(rag, "_record_usage", lambda *a, **k: None)
    monkeypatch.setattr(main, "load_book", lambda: None)
    main.state.update(retriever=retriever, error=None if retriever else "book PDF not found")
    make.calls = calls
    return make


GOOD = {"in_book": True, "answer": "k-nearest neighbours and kernel SVM (Table A.1.1).", "true_instead": "",
        "calculations": [], "used": [{"excerpt": 1, "page": 47}]}
Q = {"question": "Which algorithms are slow to scale to big data?"}


@needs_book
@pytest.mark.parametrize("bad", [
    [], None, "just text", {"answer": "no in_book field", "used": [1]},
    {"in_book": "yes", "answer": "x", "used": [1]},
    {"in_book": True, "answer": "x", "used": 1},
    {"in_book": True, "answer": "x", "used": [1], "calculations": 1},
    {"in_book": True, "answer": "x", "used": [1], "calculations": [{"name": "a"}]},
    {"in_book": True, "answer": "x", "used": []},
    {"in_book": True, "answer": "x", "used": [999]},
    {"in_book": True, "answer": "", "used": [1]},
    {"in_book": True, "answer": "The result is {value}.", "used": [1], "calculations": []},
    {"in_book": True, "answer": "It is {r}.", "used": [1], "calculations": [{"name": "r", "expression": "sqrt(-1)"}]},
    {"in_book": True, "answer": "It is {r}.", "used": [1], "calculations": [{"name": "r", "expression": "exp(1000)"}]},
    {"in_book": True, "answer": "It is {r}.", "used": [1], "calculations": [{"name": "r", "expression": "1/0"}]},
    {"in_book": True, "answer": "It is {r}.", "used": [1], "calculations": [{"name": "r", "expression": "99999**99"}]},
    {"in_book": True, "answer": "The result is {price-usd}.", "used": [1], "calculations": []},
    {"in_book": True, "answer": "It is {r} ({r.usd}).", "used": [1], "calculations": [{"name": "r", "expression": "2"}]},
])
def test_malformed_replies_give_a_controlled_503(api, bad):
    client = api(bad)
    r = client.post("/ask", json=Q)
    assert r.status_code == 503, r.text
    assert "could not be checked" in r.json()["detail"]
    assert len(api.calls) == 2  # one corrected reply was asked for, no more


@needs_book
def test_a_bad_reply_is_repaired_once(api):
    client = api({"in_book": True, "answer": "x", "used": [999]}, GOOD)
    r = client.post("/ask", json=Q)
    assert r.status_code == 200 and set(r.json()) == {"answer", "sources"}
    assert "could not be used" in api.calls[1]  # the reason was sent back to the model
    assert r.json()["sources"][0] == {"section": "A.1 Algorithm Selection Guide", "page": 47, "type": "table",
                                      "label": "Table A.1.1"}


@needs_book
def test_invalid_citation_is_never_turned_into_excerpt_1(api):
    client = api({"in_book": True, "answer": "Some fact.", "used": [999, 2]})
    r = client.post("/ask", json=Q)
    assert r.status_code == 200
    from app import main
    second = main.state["retriever"].search(Q["question"], settings.top_k)[1].chunk
    assert r.json()["sources"] and all(s["section"] == second.section and s["page"] in second.pages
                                       for s in r.json()["sources"])


@needs_book
def test_in_book_false_gives_i_dont_know(api):
    client = api({"in_book": False, "answer": "", "used": []})
    assert client.post("/ask", json=Q).json() == {"answer": "I don't know. The book does not cover this.", "sources": []}


@needs_book
def test_unsupported_true_instead_is_not_added(api):
    reply = dict(GOOD, true_instead="Quantum annealing machines solve this instantly on every dataset.")
    r = api(reply).post("/ask", json=Q)
    assert "Quantum" not in r.json()["answer"]


@needs_book
def test_set_notation_braces_are_not_taken_for_placeholders(api):
    r = api(dict(GOOD, answer="Labels are {0, 1}; classes {spam, ham} (Table A.1.1).")).post("/ask", json=Q)
    assert r.status_code == 200 and "{0, 1}" in r.json()["answer"] and "{spam, ham}" in r.json()["answer"]


@needs_book
def test_a_tiny_result_stays_nonzero_in_the_answer_and_the_working(api):
    reply = {"in_book": True, "answer": "The sigmoid at z = -25 is {value}.", "used": [1],
             "calculations": [{"name": "value", "expression": "1 / (1 + exp(25))"}]}
    r = api(reply).post("/ask", json={"question": "What is the value of the sigmoid function at z = -25?"})
    answer = r.json()["answer"]
    assert r.status_code == 200 and answer.startswith("The sigmoid at z = -25 is 1.389e-11.")
    assert "= 1.389e-11" in answer and " is 0." not in answer and "= 0." not in answer


@needs_book
@pytest.mark.parametrize("old, gradient, shown", [("1099511627776.5", "1099511627776", "0.5"),        # audit of f30b8f2
                                                  ("1099511627776.0001", "1099511627776", "0.0001"),  # audit of 1eddc8d
                                                  ("0.10000000000000001", "0.1", "1e-17")])           # audit of 1eddc8d
def test_a_real_small_difference_reaches_the_answer(api, old, gradient, shown):
    """Codex's API cases: the book's update rule with a controlled, correct expression answered 0."""
    reply = {"in_book": True, "answer": "The new weight is {w}.", "used": [1],
             "calculations": [{"name": "w", "expression": f"{old} - 1*{gradient}"}]}
    r = api(reply).post("/ask", json={"question": f"Using Equation 2.3.1, with old weight {old}, learning "
                                                  f"rate 1 and gradient {gradient}, what is the new weight?"})
    answer = r.json()["answer"]
    assert r.status_code == 200 and answer.startswith(f"The new weight is {shown}.") and f"= {shown}" in answer


@needs_book
def test_excerpt_numbers_are_removed_but_intervals_stay(api):
    answer = "The sigmoid squashes any number into the range [0, 1] [1]. Tanh gives [-1, 1] (see excerpts 1 and 2)."
    r = api(dict(GOOD, answer=answer)).post("/ask", json=Q)
    assert r.json()["answer"] == "The sigmoid squashes any number into the range [0, 1]. Tanh gives [-1, 1]."


def test_stats_skips_a_line_cut_off_in_the_usage_log(tmp_path, monkeypatch):
    import dataclasses

    from fastapi.testclient import TestClient

    from app import main

    (tmp_path / "usage.jsonl").write_text('{"total_seconds": 2.0, "input_tokens": 5, "output_tokens": 1}\n\n'
                                          '{"total_seconds": 3.', encoding="utf-8")
    monkeypatch.setattr(main, "settings", dataclasses.replace(settings, processed_dir=tmp_path))
    monkeypatch.setattr(main, "load_book", lambda: None)
    r = TestClient(main.app).get("/stats")
    assert r.status_code == 200 and r.json()["questions"] == 1 and r.json()["input_tokens"] == 5


@needs_book
def test_tokens_of_a_reply_that_was_not_json_are_counted(api, monkeypatch):
    from app import rag
    from app.llm import LLMReplyError

    client = api(GOOD)
    calls = []

    def fake(system, user):
        calls.append(user)
        if len(calls) == 1:
            e = LLMReplyError("The language model did not return valid JSON.")
            e.usage = {"input_tokens": 100, "output_tokens": 7, "seconds": 1.0}
            raise e
        return GOOD, {"input_tokens": 110, "output_tokens": 20, "seconds": 1.0}

    seen = {}
    monkeypatch.setattr(rag, "complete_json", fake)
    monkeypatch.setattr(rag, "_record_usage", lambda q, u: seen.update(u))
    assert client.post("/ask", json=Q).status_code == 200
    assert (seen["input_tokens"], seen["output_tokens"], seen["model_calls"], seen["attempts"]) == (210, 27, 2, 2)


@needs_book
def test_unexpected_error_is_a_clear_500_not_a_bare_one(api):
    r = api(RuntimeError("bug")).post("/ask", json=Q)
    assert r.status_code == 500 and "server log" in r.json()["detail"]


# ----------------------------------------------------------------------------- provider envelopes
class _Resp:
    def __init__(self, status, body, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = body if isinstance(body, str) else json.dumps(body)

    def json(self):
        if isinstance(self._body, str):
            raise ValueError("not json")
        return self._body


@pytest.mark.parametrize("provider, body", [
    ("groq", {"choices": []}), ("groq", {"choices": [{"message": {"content": None}}]}), ("groq", []), ("groq", "<html>"),
    ("gemini", {"candidates": []}), ("gemini", {"candidates": [{"content": {"parts": []}}]}), ("gemini", {"oops": 1}),
])
def test_bad_provider_envelopes_raise_llm_error(monkeypatch, provider, body):
    from app import llm

    import dataclasses
    monkeypatch.setattr(llm, "settings", dataclasses.replace(settings, llm_provider=provider,
                                                             groq_api_key="test", gemini_api_key="test"))
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: _Resp(200, body))
    with pytest.raises(llm.LLMError):
        llm.complete_json("s", "u")


@pytest.mark.parametrize("content", ["[]", "null", "not json", "1"])
def test_model_text_that_is_not_a_json_object_is_a_reply_error(monkeypatch, content):
    from app import llm

    import dataclasses
    monkeypatch.setattr(llm, "settings", dataclasses.replace(settings, llm_provider="groq", groq_api_key="test"))
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: _Resp(200, {"choices": [{"message": {"content": content}}]}))
    with pytest.raises(llm.LLMReplyError):
        llm.complete_json("s", "u")


# ----------------------------------------------------------------------------- page citations
PAGE_CASES = [
    ("What is information gain?", "Information gain is the reduction in impurity achieved by a split", 34),
    ("Define Laplace (add-one) smoothing.", "Laplace (add-one) smoothing adds a small imaginary count", 31),
    ("What are Gaussian, Bernoulli and multinomial Naive Bayes?", "Gaussian, Bernoulli and multinomial Naïve Bayes", 31),
    ("What does dropout do during training?", "randomly switches off a fraction", 41),
    ("What does the elbow method plot?", "elbow", 44),
]


@needs_book
@pytest.mark.parametrize("question, phrase, page", PAGE_CASES)
def test_fact_is_cited_on_the_page_it_is_printed_on(api, question, phrase, page):
    """Real extraction and retrieval; only the model's prose and excerpt choice are faked.
    The fake answers with the book's own sentence and cites the excerpt that contains it,
    without naming a page, so the page comes from the chunk's page provenance."""

    def fake(user):
        blocks = re.split(r"\n\n(?=\[\d+\] \()", user)
        n = next(int(re.match(r"\[(\d+)\]", b).group(1)) for b in blocks[1:] if phrase.lower() in b.lower())
        body = next(b for b in blocks[1:] if b.startswith(f"[{n}]"))
        i = body.lower().find(phrase.lower())
        sentence = body[i:i + 160]
        return {"in_book": True, "answer": sentence, "calculations": [], "used": [n]}

    r = api(fake).post("/ask", json={"question": question})
    assert r.status_code == 200, r.text
    assert [s["page"] for s in r.json()["sources"]] == [page]


@needs_book
def test_page_named_by_the_model_is_used_when_it_is_valid():
    from app.rag import pick_pages
    from app.retrieval import Retriever

    chunk = next(c for c in Retriever.load_or_build().chunks if "Information gain is the reduction" in c.text)
    assert chunk.pages == [33, 34]
    assert pick_pages(chunk, "anything", 34) == [34]
    assert pick_pages(chunk, "anything", 33) == [33]
    assert pick_pages(chunk, "Information gain is the reduction in impurity achieved by a split", 99) == [34]
    # a clear word match beats a wrong page named by the model
    answer = "Information gain is the reduction in impurity achieved by a split: parent impurity minus the size-weighted average of the children."
    assert pick_pages(chunk, answer, 33) == [34]
    assert pick_pages(chunk, answer, [33, 34]) == [34]  # a one-fact answer stays on one page


@needs_book
def test_an_answer_with_facts_from_both_pages_cites_both(api):
    """The audit's case: split, impurity and entropy (page 33) plus "Gini is faster" (page 34), with the
    model naming both pages. The whole-answer word match favours page 33 (about 40 words to 19), but
    page 34 must not be lost."""
    from app import main

    chunk = next(c for c in main.state["retriever"].chunks if "Definition 7.1.2" in c.text)
    parts = dict(chunk.page_parts())
    answer = (parts[33].split("Entropy.")[0] + "Entropy measures the average uncertainty about the class of an "
              "example drawn at random from a group. It is measured in bits. Gini is faster than entropy.")

    def fake(user):
        blocks = re.split(r"\n\n(?=\[\d+\] \()", user)
        n = next(int(re.match(r"\[(\d+)\]", b).group(1)) for b in blocks[1:] if "Definition 7.1.2" in b)
        return {"in_book": True, "answer": answer, "used": [{"excerpt": n, "page": 33}, {"excerpt": n, "page": 34}]}

    r = api(fake).post("/ask", json={"question": "Define split, impurity, entropy and Gini index."})
    assert r.status_code == 200, r.text
    pages = [s["page"] for s in r.json()["sources"] if s["section"] == chunk.section]
    assert pages == [33, 34] and all(isinstance(p, int) for p in pages)


@needs_book
def test_formula_sources_have_an_empty_public_label():
    from app.retrieval import Retriever

    f = next(c for c in Retriever.load_or_build().chunks if c.type == "formula")
    assert f.label.startswith("Equation") and f.source()["label"] == ""


def test_extract_has_no_control_characters():
    assert chr(8) not in (ROOT / "app" / "extract.py").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- index cache
class _FakeEmbedder:
    def _v(self, texts):
        for t in texts:
            v = np.random.default_rng(abs(hash(t)) % (2 ** 32)).random(8).astype("float32")
            yield v / np.linalg.norm(v)

    passage_embed = query_embed = _v


@needs_book
def test_changed_figure_description_or_corrupt_cache_rebuilds_the_index(tmp_path, monkeypatch):
    from app.retrieval import Retriever

    monkeypatch.setattr(Retriever, "_embedder", staticmethod(lambda: _FakeEmbedder()))
    desc = tmp_path / "figure_descriptions.json"
    shutil.copy(settings.figure_descriptions, desc)
    kw = dict(pdf_path=settings.book_path, out_dir=tmp_path / "processed", desc_path=desc, figures_dir=tmp_path / "figures")

    r1 = Retriever.load_or_build(**kw)
    tree = next(c for c in r1.chunks if c.label == "Figure 7.1.1")
    assert "MARKER-123" not in tree.text

    d = json.loads(desc.read_text(encoding="utf-8"))
    d["Figure 7.1.1"] += " MARKER-123"
    desc.write_text(json.dumps(d), encoding="utf-8")
    r2 = Retriever.load_or_build(**kw)
    assert "MARKER-123" in next(c for c in r2.chunks if c.label == "Figure 7.1.1").text

    (tmp_path / "processed" / "chunks.json").write_text("{broken", encoding="utf-8")
    r3 = Retriever.load_or_build(**kw)  # rebuilt, not an error
    assert len(r3.chunks) == len(r2.chunks)

    np.save(tmp_path / "processed" / "vectors.npy", np.zeros((3, 8), dtype="float32"))  # wrong shape
    assert len(Retriever.load_or_build(**kw).chunks) == len(r2.chunks)


@needs_book
def test_cache_with_wrong_vector_columns_or_bad_values_is_rebuilt(tmp_path, monkeypatch):
    from app.retrieval import Retriever

    monkeypatch.setattr(Retriever, "_embedder", staticmethod(lambda: _FakeEmbedder()))
    kw = dict(pdf_path=settings.book_path, out_dir=tmp_path / "processed", desc_path=settings.figure_descriptions,
              figures_dir=tmp_path / "figures")
    good = Retriever.load_or_build(**kw)
    n, proc = len(good.chunks), tmp_path / "processed"
    meta_p = proc / "index_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert meta["vector_shape"] == [n, 8]

    not_a_number = np.ones((n, 8), dtype="float32")
    not_a_number[3, 2] = np.nan
    for vectors, recorded in [(np.zeros((n, 1), "float32"), [n, 8]),  # right rows, wrong columns (the audit's case)
                              (np.zeros((n, 1), "float32"), [n, 1]),  # agrees with itself, not with the model
                              (not_a_number, [n, 8])]:
        np.save(proc / "vectors.npy", vectors)
        meta_p.write_text(json.dumps(dict(meta, vector_shape=recorded)), encoding="utf-8")
        r = Retriever.load_or_build(**kw)
        assert r.index.d == 8 and np.load(proc / "vectors.npy").shape == (n, 8)
        assert r.search("What is overfitting?")

    def no_build(*a, **k):
        raise AssertionError("a valid cache must be reused, not rebuilt")

    monkeypatch.setattr(Retriever, "build", classmethod(no_build))
    assert len(Retriever.load_or_build(**kw).chunks) == n


# ----------------------------------------------------------------------------- evaluator
def test_evaluator_rejects_wrong_answers_and_mismatched_sources():
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate

    q = next(x for x in json.loads((ROOT / "tests" / "questions.json").read_text(encoding="utf-8")) if x["id"] == "A1")
    right = {"section": "A.1 Algorithm Selection Guide", "page": 47, "type": "table", "label": "Table A.1.1"}
    good = evaluate.score(q, {"answer": "k-nearest neighbours and kernel SVM are slow.", "sources": [right]})
    assert good == {"answer_ok": True, "source_ok": True}
    false = evaluate.score(q, {"answer": "It is false that k-nearest neighbours and kernel SVM are slow.", "sources": [right]})
    assert not false["answer_ok"]
    wrong_label = evaluate.score(q, {"answer": "k-NN and kernel SVM", "sources": [dict(right, label="Table 3.5.1")]})
    wrong_page = evaluate.score(q, {"answer": "k-NN and kernel SVM", "sources": [dict(right, page=18)]})
    split_pair = evaluate.score(q, {"answer": "k-NN and kernel SVM",
                                    "sources": [dict(right, label="Table 3.5.1"), dict(right, page=18)]})
    assert not wrong_label["source_ok"] and not wrong_page["source_ok"] and not split_pair["source_ok"]


# ----------------------------------------------------------------------------- "no" answers name the alternative
def _table_excerpt(user, label):
    return int(re.search(r"\[(\d+)\] \(table, " + re.escape(label), user).group(1))


@needs_book
def test_a_no_answer_from_a_table_gets_the_alternative_from_a_follow_up(api):
    first = lambda u: {"in_book": True, "answer": "No, ridge regression does not set weights exactly to zero.",
                       "true_instead": "", "calculations": [], "used": [_table_excerpt(u, "Table 3.5.1")]}
    follow = {"true_instead": "Lasso sets weights exactly to zero."}
    r = api(first, follow).post("/ask", json={"question": "Does ridge regression set weights to exactly zero?"})
    assert r.status_code == 200 and "Lasso" in r.json()["answer"]
    assert len(api.calls) == 2


@needs_book
def test_alternative_is_added_when_only_the_method_name_is_new(api):
    """The live run of 11 Dec (Gemini, eb633a1): the answer already said "rarely sets any weight exactly to
    zero", so "Lasso sets weights exactly to zero." added only one new word and was dropped; A4 lost lasso."""
    first = lambda u: {"in_book": True, "answer": "No, ridge regression does not set weights exactly to zero; according "
                       "to Table 3.5.1, it rarely sets any weight exactly to zero.", "true_instead": "",
                       "calculations": [], "used": [_table_excerpt(u, "Table 3.5.1")]}
    r = api(first, {"true_instead": "Lasso sets weights exactly to zero."}).post(
        "/ask", json={"question": "Does ridge regression set weights to exactly zero?"})
    assert r.status_code == 200 and r.json()["answer"].endswith("rarely sets any weight exactly to zero. "
                                                                "Lasso sets weights exactly to zero.")


@needs_book
def test_a_bare_name_or_a_repeat_is_not_added(api):
    first = lambda u: {"in_book": True, "answer": "No, ridge regression does not set weights exactly to zero.",
                       "true_instead": "", "calculations": [], "used": [_table_excerpt(u, "Table 3.5.1")]}
    for follow in ("Lasso", "Ridge regression does not set weights exactly to zero."):
        r = api(first, {"true_instead": follow}).post(
            "/ask", json={"question": "Does ridge regression set weights to exactly zero?"})
        assert r.json()["answer"] == "No, ridge regression does not set weights exactly to zero."


@needs_book
def test_a_repeat_in_another_word_form_is_not_added(api):
    """The full run on ebb6396 (Gemini): the answer already named lasso, and "Lasso regression sets weights
    exactly to zero." was added only because "sets" differed from "set"; the answer then said it twice."""
    answer = ("No - the book says the opposite: according to Table 3.5.1, ridge regression does not set weights "
              "exactly to zero, whereas lasso does.")
    first = lambda u: {"in_book": True, "answer": answer, "true_instead": "Lasso regression sets weights exactly to zero.",
                       "calculations": [], "used": [_table_excerpt(u, "Table 3.5.1")]}
    r = api(first).post("/ask", json={"question": "Does ridge regression set weights to exactly zero?"})
    assert r.json()["answer"] == answer


@needs_book
def test_follow_up_that_the_excerpts_do_not_support_is_dropped(api):
    first = lambda u: {"in_book": True, "answer": "No, ridge regression does not set weights exactly to zero.",
                       "true_instead": "", "calculations": [], "used": [_table_excerpt(u, "Table 3.5.1")]}
    r = api(first, {"true_instead": "Quantum annealing hardware zeroes every coefficient instantly."}).post(
        "/ask", json={"question": "Does ridge regression set weights to exactly zero?"})
    assert r.status_code == 200 and "Quantum" not in r.json()["answer"]


def _excerpt_with(user, phrase):
    """The number of the excerpt in the prompt whose text contains the phrase."""
    starts = [(m.start(), int(m.group(1))) for m in re.finditer(r"^\[(\d+)\] \(", user, re.M)]
    for (pos, n), (end, _) in zip(starts, starts[1:] + [(len(user), 0)]):
        if phrase in user[pos:end]:
            return n
    raise AssertionError(f"no excerpt contains {phrase!r}")


A4_CITED = lambda answer: lambda u: {
    "in_book": True, "answer": answer, "true_instead": "", "calculations": [],
    "used": [_table_excerpt(u, "Table 3.5.1"), _excerpt_with(u, "Definition 3.5.1")]}
A4_ANSWER = ('No, ridge regression does not set weights exactly to zero (the table shows "no" and the text says '
             'it "rarely sets any weight exactly to zero").')


@needs_book
def test_a_true_sentence_from_an_excerpt_the_answer_did_not_cite_is_added_and_cited(api):
    """The Groq run of 11 Dec on ed1a239 (tests/results_demo_remaining_review_01): the answer cited Table 3.5.1
    and the p. 17 text; the follow-up's true sentence quoted the p. 18 lasso paragraph, which the model was
    shown but did not cite, and it was dropped, so A4 did not name lasso."""
    follow = {"true_instead": 'Lasso regression sets weights exactly to zero, as the table shows "yes" for that row '
                              'and the text says it "tends to drive many weights to exactly zero."'}
    r = api(A4_CITED(A4_ANSWER), follow).post(
        "/ask", json={"question": "Does ridge regression set weights to exactly zero?"})
    body = r.json()
    assert r.status_code == 200 and "Lasso regression sets weights exactly to zero" in body["answer"]
    pages = [(s["page"], s["type"], s["label"]) for s in body["sources"]]
    assert (18, "table", "Table 3.5.1") in pages and (17, "text", "") in pages and (18, "text", "") in pages


@needs_book
def test_a_sentence_another_excerpt_seems_to_back_is_dropped_when_a_table_contradicts_it(api):
    """The lasso paragraph has most of the words, but Table 3.5.1 says ordinary least squares does not."""
    follow = {"true_instead": "Ordinary least squares tends to drive many weights to exactly zero."}
    r = api(A4_CITED(A4_ANSWER), follow).post(
        "/ask", json={"question": "Does ridge regression set weights to exactly zero?"})
    body = r.json()
    assert r.status_code == 200 and body["answer"] == A4_ANSWER
    assert (18, "text", "") not in [(s["page"], s["type"], s["label"]) for s in body["sources"]]


@needs_book
def test_no_follow_up_for_an_ordinary_answer(api):
    r = api(GOOD).post("/ask", json=Q)
    assert r.status_code == 200 and len(api.calls) == 1


@pytest.fixture(scope="module")
def ridge_table():
    from app.retrieval import Retriever

    return next(c for c in Retriever.load_or_build().chunks if c.label == "Table 3.5.1")


@needs_book
@pytest.mark.parametrize("sentence, kept", [
    ("Lasso sets weights exactly to zero.", True),
    ("The book says lasso sets weights exactly to zero, not ridge regression.", True),
    ("Unlike ridge, lasso sets weights exactly to zero.", True),
    ("Ridge rarely sets any weight exactly to zero, whereas lasso does.", True),
    ("Ordinary least squares has a direct formula; lasso does not.", True),
    ("Ordinary least squares sets weights exactly to zero.", False),  # the audit's case: that cell says "no"
    ("Ridge sets weights exactly to zero, not lasso.", False),
    ("Lasso and ridge set weights exactly to zero.", False),
    ("Lasso uses a penalty of the sum of squares.", False),
    ("Ordinary least squares handles correlated features well.", False),
    ("Lasso does not set weights exactly to zero.", False),
])
def test_added_table_sentence_must_keep_each_property_with_the_right_method(ridge_table, sentence, kept):
    from app import rag

    hit = type("Hit", (), {"chunk": ridge_table})()
    assert rag._supported(sentence, [hit]) is kept


@needs_book
def test_wrong_table_alternative_is_not_added_to_the_answer(api):
    first = lambda u: {"in_book": True, "answer": "No, ridge regression does not set weights exactly to zero.",
                       "true_instead": "Ordinary least squares sets weights exactly to zero.", "calculations": [],
                       "used": [_table_excerpt(u, "Table 3.5.1")]}
    r = api(first).post("/ask", json={"question": "Does ridge regression set weights to exactly zero?"})
    assert r.status_code == 200 and "Ordinary least squares" not in r.json()["answer"]


@needs_book
def test_token_counts_add_up_over_the_repair_and_the_follow_up(api, monkeypatch):
    from app import rag

    client = api(GOOD)
    replies = [({"in_book": True, "answer": "x", "used": [999]}, {"input_tokens": 100, "output_tokens": 10}),
               (lambda u: {"in_book": True, "answer": "No, ridge regression does not set weights exactly to zero.",
                           "true_instead": "", "calculations": [], "used": [_table_excerpt(u, "Table 3.5.1")]},
                {"input_tokens": 120, "output_tokens": 20}),
               ({"true_instead": "Lasso sets weights exactly to zero."}, {"input_tokens": 50, "output_tokens": 5})]

    def fake(system, user):
        data, usage = replies.pop(0)
        return (data(user) if callable(data) else data), dict(usage, provider="fake", seconds=0.1)

    seen = {}
    monkeypatch.setattr(rag, "complete_json", fake)
    monkeypatch.setattr(rag, "_record_usage", lambda q, u: seen.update(u))
    r = client.post("/ask", json={"question": "Does ridge regression set weights to exactly zero?"})
    assert r.status_code == 200 and "Lasso" in r.json()["answer"]
    assert (seen["input_tokens"], seen["output_tokens"], seen["model_calls"]) == (270, 35, 3)
    assert seen["attempts"] == 2 and seen["follow_up"] is True


# The same check on six other tables (third audit, 11 Dec). It is a check on words and table cells, and these
# cases show its limits: the ones marked xfail are judged wrong today and are listed in README and TEST_REPORT.
_MISS = "known limit of the word-and-cell check"
OTHER_TABLES = [
    ("Table A.1.1", "Naïve Bayes scales to big data.", True),
    ("Table A.1.1", "Decision trees do not need scaling.", True),
    pytest.param("Table A.1.1", "Linear regression is slow to scale to big data.", False,
                 marks=pytest.mark.xfail(strict=True, reason=_MISS + ": a 'yes' cell is only checked for 'not'")),
    pytest.param("Table A.1.1", "Neural networks are slow to scale to big data.", False,
                 marks=pytest.mark.xfail(strict=True, reason=_MISS + ": a 'yes' cell is only checked for 'not'")),
    ("Table A.1.1", "Kernel SVM scales to big data.", False),
    ("Table A.1.1", "Naïve Bayes needs scaling.", False),
    ("Table A.1.1", "Gradient boosting has high interpretability.", False),
    ("Table 6.2.1", "k-NN needs feature scaling, whereas Naïve Bayes does not.", True),
    ("Table 6.2.1", "Naïve Bayes needs feature scaling.", False),
    ("Table 6.2.1", "k-NN handles many features well.", False),
    ("Table 7.2.1", "Gradient boosting trains learners one after another.", True),
    pytest.param("Table 7.2.1", "Bagging trains learners one after another.", False,
                 marks=pytest.mark.xfail(strict=True, reason=_MISS + ": 'Bagging' alone does not name "
                                                                     "the column 'Bagging / random forest'")),
    ("Table 7.2.1", "Gradient boosting mainly reduces variance.", False),
    ("Table 7.2.1", "Random forest mainly reduces bias.", False),
    pytest.param("Table 4.4.1", "Generative models can create new examples.", True,
                 marks=pytest.mark.xfail(strict=True, reason=_MISS + ": the row 'Examples' is also named, "
                                                                     "and its cell does not fit")),
    ("Table 4.4.1", "Discriminative models can create new examples.", False),
    ("Table 4.4.1", "Discriminative models handle missing feature values naturally.", False),
    ("Table 8.2.1", "The sigmoid output range is 0 to 1.", True),
    pytest.param("Table 8.2.1", "The tanh output range is 0 to 1.", False,
                 marks=pytest.mark.xfail(strict=True, reason=_MISS + ": the cell '-1 to 1' loses its sign")),
    ("Table 8.2.1", "ReLU output range is -1 to 1.", False),
    ("Table 2.3.1", "Batch gradient descent is very smooth.", True),
    pytest.param("Table 2.3.1", "Batch gradient descent is noisy.", False,
                 marks=pytest.mark.xfail(strict=True, reason=_MISS + ": the column 'Stability' is not named")),
    ("Table 3.5.1", "Ridge has no direct formula.", False),
    pytest.param("Table 3.5.1", "OLS sets weights exactly to zero.", False,
                 marks=pytest.mark.xfail(strict=True, reason=_MISS + ": an abbreviation does not name the row")),
]


@pytest.fixture(scope="module")
def tables():
    from app.retrieval import Retriever

    return {c.label: c for c in Retriever.load_or_build().chunks if c.type == "table"}


@needs_book
@pytest.mark.parametrize("label, sentence, true", OTHER_TABLES)
def test_table_check_on_other_tables(tables, label, sentence, true):
    from app import rag

    hit = type("Hit", (), {"chunk": tables[label]})()
    assert rag._supported(sentence, [hit]) is true


# ----------------------------------------------------------------------------- a calculation that uses an earlier one's name
def test_a_calculation_may_use_the_name_of_an_earlier_one():
    """Groq, 11 Dec, A3 on the web page: 'pred_usd' = pred * 1000 was refused twice ('names such as pred
    are not allowed'), and the question got a 503. The earlier expression now takes the name's place."""
    from app import rag
    calcs = [rag.Calculation(name="pred", expression="40 + 2.1*70 - 1.5*5", unit="thousand dollars"),
             rag.Calculation(name="pred_usd", expression="pred * 1000", unit="dollars")]
    out = rag._calculate("The price is {pred_usd} dollars.", calcs)
    assert out.startswith("The price is 179,500 dollars.")
    assert "(40 + 2.1 × 70 − 1.5 × 5) × 1000 = 179,500" in out


def test_a_name_that_is_not_an_earlier_calculation_is_still_refused():
    from app import rag
    for calcs in ([rag.Calculation(name="a", expression="price * 1000")],
                  [rag.Calculation(name="b", expression="later + 1"), rag.Calculation(name="later", expression="2")],
                  [rag.Calculation(name="pred", expression="2"), rag.Calculation(name="x", expression="predicted * 3")]):
        with pytest.raises(rag.BadReply):
            rag._calculate("{x}", calcs)
