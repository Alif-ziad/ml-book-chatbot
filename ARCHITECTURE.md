# Architecture

## Overview

```
                    build time (scripts/build_index.py, or on first start)
  PDF ──► extract.py ──► blocks ──► chunks.py ──► chunks ──► retrieval.py ──► FAISS vectors + BM25
          (PyMuPDF)      text        + figure         144       (fastembed        saved in
                         table       descriptions               bge-small)        data/processed/
                         figure      (data/figure_descriptions.json)
                         formula

                    question time (POST /ask)
  question ─► main.py ─► checks ─► retrieval.search ─► top 6 chunks ─► rag.py ─► llm.py ─► JSON
               (400 if empty/    (dense + BM25,        │                 (prompt)   (Groq or
                too long)         fused; named          │                            Gemini)
                                  table/figure forced)  │
                                                         └─ best cosine < 0.45 ─► "I don't know"
  JSON ─► calculator.py (expressions evaluated in Python) ─► answer + working ─► sources ─► response
```

## Components

| File | Job | Main decisions |
|---|---|---|
| `app/extract.py` | Read every page and return ordered blocks: `text`, `table`, `figure`, `formula`, each with its section, chapter, page and label | Layout rules from font size and position. Running headers removed. Tables rebuilt from word positions. Figures cut out as PNG with the words inside them kept. Equations rebuilt as one line. The contents pages (3-4) are skipped. |
| `app/chunks.py` | Group blocks into chunks | Never crosses a section. Tables, figures and formulas are their own chunk. Definitions, worked examples and key ideas are never split. Short paragraphs are packed to about 220 words. |
| `app/retrieval.py` | Find the chunks for a question | fastembed `bge-small-en-v1.5` (ONNX, CPU) with FAISS inner product. BM25 for exact terms. Reciprocal rank fusion. A table, figure or equation named in the question is put first. The index is cached with the PDF's SHA-256 and rebuilt if the book changes. |
| `app/llm.py` | Call the model | Groq or Gemini over HTTP (httpx). JSON output, temperature 0. Two retries on 429/5xx/network errors. A wrong key gives a clear error. |
| `app/rag.py` | Build the prompt and turn the model's JSON into the response | Numbered excerpts with type, label, section and page. The model returns `in_book`, `answer`, `calculations`, `used`. Sources come from `used`. |
| `app/calculator.py` | Do the arithmetic | Python `ast` with a whitelist (numbers, + − × ÷ power, brackets, exp/log/sqrt). Anything else is rejected, not executed. |
| `app/main.py` | HTTP API | `POST /ask`, `GET /health`, `GET /stats`, `GET /` (web page). 400 for bad input, 503 for model or book problems. |

## Data shapes

**Chunk** (`data/processed/chunks.json`):
```json
{"id": 100, "type": "figure", "section": "7.1 Decision Trees", "chapter": "Chapter 7: Trees, Ensembles and Support Vector Machines",
 "page": 33, "pages": [33], "label": "Figure 7.1.1",
 "text": "Figure 7.1.1. A two-level decision tree ... \nDescription of the figure: ... \nWords printed inside the figure: ...",
 "search_text": "Chapter 7 ... | 7.1 Decision Trees\n..."}
```

**Model reply** (asked for in the system prompt):
```json
{"in_book": true,
 "answer": "The model predicts {price} thousand dollars.",
 "calculations": [{"name": "price", "expression": "40 + 2.1*70 - 1.5*5", "unit": "thousand dollars"}],
 "used": [1, 2]}
```

**API response:**
```json
{"answer": "The model predicts 179.5 thousand dollars.\n\nWorking (calculated in Python): price: 40 + 2.1 × 70 − 1.5 × 5 = 179.5 thousand dollars.",
 "sources": [{"section": "3.2 Fitting by Least Squares", "page": 16, "type": "text", "label": ""}]}
```

## Why these choices

- **PyMuPDF instead of pdfplumber or pypdf.** It gives spans with font, size and position, which the table, caption and heading rules need. pdfplumber dropped spaces on this LaTeX file.
- **Custom table rebuilding instead of `find_tables()`.** The tables have no vertical lines, so cell borders cannot be detected. Word positions are reliable in a LaTeX document.
- **Committed figure descriptions instead of a vision model at run time.** The figures do not change, so describing them once is cheaper, faster and repeatable. The task allows it.
- **Hybrid search.** Embeddings are weak at exact tokens such as "0.45", "k-NN" and "AUC", and BM25 misses paraphrases. Fusion is simple and has no weights to tune.
- **fastembed instead of sentence-transformers.** It is the same kind of model without PyTorch: a smaller install and faster start.
- **The model writes expressions and Python calculates.** Language models make arithmetic slips. A whitelisted AST calculator is exact and safe to run on model output.
- **Two "I don't know" checks.** A cheap similarity threshold catches questions that have nothing to do with the book without spending a model call. The model's `in_book` flag catches near-topic questions the book does not answer.

## Limits

See "What doesn't work well" in `README.md`.
