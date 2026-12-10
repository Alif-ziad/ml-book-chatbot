"""FastAPI app.  Run:  uvicorn app.main:app --reload   then POST /ask  {"question": "..."}"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .config import settings
from .llm import LLMError
from .rag import answer_question
from .retrieval import Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("bookbot")

state: dict = {"retriever": None, "error": None}


def load_book() -> None:
    """Load the saved index, or build it from the PDF. A missing or unreadable PDF is reported, not fatal."""
    try:
        state["retriever"] = Retriever.load_or_build()
        state["error"] = None
        log.info("book loaded: %d chunks", len(state["retriever"].chunks))
    except Exception as e:  # noqa: BLE001 - any failure here means "book not available"
        state["retriever"] = None
        state["error"] = str(e)
        log.error("could not load the book: %s", e)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_book()
    yield


app = FastAPI(title="Machine Learning Essentials - book chatbot", version="1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., description="A question about the book",
                          examples=["Which algorithms in the book do not scale well to big data?"])


class Source(BaseModel):
    section: str
    page: int
    type: Literal["text", "table", "figure", "formula"]
    label: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.exception_handler(RequestValidationError)
async def bad_request(_: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={
        "detail": 'Send JSON like {"question": "your question"}; the question must be text.',
        "errors": json.loads(json.dumps(exc.errors(), default=str))})


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> dict:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="The question is empty. Please type a question about the book.")
    if len(question) > settings.max_question_chars:
        raise HTTPException(status_code=400,
                            detail=f"The question is too long ({len(question)} characters; the limit is {settings.max_question_chars}).")
    try:
        question.encode("utf-8")
    except UnicodeEncodeError:  # JSON can carry a broken character ("\ud800") that no text encoding accepts
        raise HTTPException(status_code=400, detail="The question contains a character that is not valid text.") from None
    if state["retriever"] is None:
        raise HTTPException(status_code=503, detail=f"The book is not loaded: {state['error']}")
    try:
        return answer_question(question, state["retriever"])
    except LLMError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001 - never a bare "Internal Server Error"
        log.exception("unexpected error while answering: %s", question[:200])
        raise HTTPException(status_code=500, detail="Something went wrong while answering this question; "
                            "the details are in the server log.") from e


@app.get("/health")
def health() -> dict:
    r = state["retriever"]
    return {"status": "ok" if r else "book not loaded", "error": state["error"],
            "chunks": len(r.chunks) if r else 0, "llm_provider": settings.llm_provider}


@app.get("/stats")
def stats() -> dict:
    """Speed and token use of the questions answered so far (bonus: cost and speed tracking)."""
    p = settings.processed_dir / "usage.jsonl"
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines() if p.exists() else []:
        try:
            row = json.loads(line)
        except ValueError:  # an empty line, or one cut off when the server stopped while writing it
            continue
        if isinstance(row, dict):
            rows.append(row)
    if not rows:
        return {"questions": 0}
    secs = sorted(r.get("total_seconds") or 0 for r in rows)
    return {"questions": len(rows),
            "median_seconds": secs[len(secs) // 2],
            "max_seconds": secs[-1],
            "input_tokens": sum(r.get("input_tokens") or 0 for r in rows),
            "output_tokens": sum(r.get("output_tokens") or 0 for r in rows)}


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
