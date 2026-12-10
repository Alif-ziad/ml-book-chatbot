"""Offline tests: no API key needed. The language model is replaced by a fake that returns fixed JSON.

Run:  python -m pytest -q
Tests that need the book skip themselves if data/Machine_Learning_Essentials.pdf is missing.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import calculator  # noqa: E402
from app.config import settings  # noqa: E402

needs_book = pytest.mark.skipif(not settings.book_path.exists(), reason="book PDF not in data/")


# ----------------------------------------------------------------------------- calculator
def test_calculator_basic():
    assert calculator.evaluate("40 + 2.1*70 - 1.5*5") == pytest.approx(179.5)
    assert calculator.evaluate("1/(1+exp(-2))") == pytest.approx(0.880797, rel=1e-5)
    assert calculator.evaluate("95 / 300") == pytest.approx(0.316667, rel=1e-5)
    assert calculator.evaluate("40 + 2.1 × 100 − 1.5 × 20") == pytest.approx(220)


@pytest.mark.parametrize("bad", ["__import__('os').system('dir')", "open('x')", "a + 1", "1/0", "2**10000", ""])
def test_calculator_rejects_unsafe_or_bad(bad):
    with pytest.raises(calculator.CalcError):
        calculator.evaluate(bad)


def test_calculator_formatting():
    assert calculator.fmt(179.5) == "179.5"
    assert calculator.fmt(220.0) == "220"
    assert calculator.fmt(2 / 3) == "0.6667"
    assert calculator.pretty("40 + 2.1*70 - 1.5*5") == "40 + 2.1 × 70 − 1.5 × 5"


# ----------------------------------------------------------------------------- extraction
@needs_book
def test_extraction_finds_all_tables_figures_formulas():
    from app.extract import parse_document

    blocks = parse_document(settings.book_path)
    labels = {b.label for b in blocks if b.label}
    assert sum(1 for b in blocks if b.type == "table") == 15
    assert sum(1 for b in blocks if b.type == "figure") == 18
    assert {"Equation 2.2.1", "Equation 2.3.1", "Equation 3.1.1", "Equation 4.1.1"} <= labels
    guide = next(b for b in blocks if b.label == "Table A.1.1")
    assert guide.page == 47
    rows = {r[0]: r for r in guide.extra["rows"]}
    assert rows["Kernel SVM"][3] == "slow" and rows["k-nearest neighbours"][3] == "slow"
    tree = next(b for b in blocks if b.label == "Figure 7.1.1")
    assert tree.page == 33 and tree.section == "7.1 Decision Trees"
    sigmoid = next(b for b in blocks if b.label == "Equation 4.1.1")
    assert "(1) / (1 + e^(−z))" in sigmoid.text


# ----------------------------------------------------------------------------- API with a fake model


@pytest.fixture()
def client(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main, rag

    if settings.book_path.exists():
        from app.retrieval import Retriever
        retriever = Retriever.load_or_build()
    else:
        retriever = None

    def fake_llm(system, user):
        if "capital of France" in user:
            return {"in_book": False, "answer": "", "calculations": [], "used": []}, {}
        if "70 square metre" in user:
            return {"in_book": True,
                    "answer": "The model predicts {price} thousand dollars.",
                    "calculations": [{"name": "price", "expression": "40 + 2.1*70 - 1.5*5", "unit": "thousand dollars"}],
                    "used": [1]}, {}
        if "boom" in user:
            raise rag.LLMError("The language model is not answering right now (test).")
        return {"in_book": True, "answer": "k-nearest neighbours and kernel SVM (Table A.1.1).",
                "calculations": [], "used": [1]}, {}

    monkeypatch.setattr(rag, "complete_json", fake_llm)
    monkeypatch.setattr(rag, "_record_usage", lambda *a, **k: None)
    monkeypatch.setattr(main, "load_book", lambda: None)
    main.state.update(retriever=retriever, error=None if retriever else "book PDF not found")
    with TestClient(main.app) as c:
        yield c


def test_empty_question_is_rejected(client):
    r = client.post("/ask", json={"question": "   "})
    assert r.status_code == 400 and "empty" in r.json()["detail"]


def test_missing_or_wrong_field_is_rejected(client):
    assert client.post("/ask", json={}).status_code == 400
    assert client.post("/ask", json={"question": 123}).status_code == 400
    assert client.post("/ask", content=b"not json", headers={"Content-Type": "application/json"}).status_code == 400


def test_too_long_question_is_rejected(client):
    assert client.post("/ask", json={"question": "x" * 1001}).status_code == 400


def test_question_with_a_broken_character_is_rejected(client):
    r = client.post("/ask", content=b'{"question": "What is overfitting? \\ud800"}',
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and "not valid text" in r.json()["detail"]


@needs_book
def test_answer_has_sources_in_the_required_shape(client):
    r = client.post("/ask", json={"question": "Which algorithms do not scale well to big data?"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"answer", "sources"}
    s = body["sources"][0]
    assert set(s) == {"section", "page", "type", "label"}
    assert s["type"] in {"text", "table", "figure", "formula"} and 1 <= s["page"] <= 48


@needs_book
def test_calculation_is_done_in_python(client):
    r = client.post("/ask", json={"question": "Predict the price of a 70 square metre house that is 5 years old."})
    a = r.json()["answer"]
    assert "179.5" in a and "40 + 2.1 × 70 − 1.5 × 5 = 179.5" in a


@needs_book
def test_not_in_book_gives_i_dont_know_and_no_sources(client):
    r = client.post("/ask", json={"question": "What is the capital of France?"})
    assert r.json() == {"answer": "I don't know. The book does not cover this.", "sources": []}


@needs_book
def test_llm_failure_returns_503(client):
    r = client.post("/ask", json={"question": "What is gradient descent? boom"})
    assert r.status_code == 503 and "not answering" in r.json()["detail"]


def test_book_not_loaded_returns_503(client):
    from app import main

    main.state.update(retriever=None, error="Cannot open the PDF at data/missing.pdf")
    r = client.post("/ask", json={"question": "What is overfitting?"})
    assert r.status_code == 503 and "not loaded" in r.json()["detail"]


def test_unreadable_pdf_gives_clear_error(tmp_path):
    from app.extract import parse_document

    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"this is not a pdf")
    with pytest.raises(RuntimeError, match="Cannot open the PDF"):
        parse_document(bad)
