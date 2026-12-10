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
  JSON ─► reply checks (pydantic schema, cited excerpts exist) ─► calculator.py (expressions evaluated in Python)
       ─► answer + working ─► sources (page chosen inside page-spanning chunks) ─► response
       (a reply that fails a check is sent back once with the reason; a second failure is a 503)
```

## Components

| File | Job | Main decisions |
|---|---|---|
| `app/extract.py` | Read every page and return ordered blocks: `text`, `table`, `figure`, `formula`, each with its section, chapter, page and label | Layout rules from font size and position. Running headers removed. Tables rebuilt from word positions. Figures cut out as PNG with the words inside them kept. Equations rebuilt as one line. The contents pages (3-4) are skipped. |
| `app/chunks.py` | Group blocks into chunks | Never crosses a section. Tables, figures and formulas are their own chunk. Definitions, worked examples and key ideas are never split. Short paragraphs from the same page are packed to about 220 words. A chunk that runs over a page break keeps `extra.page_starts` (where each page's text begins). |
| `app/retrieval.py` | Find the chunks for a question | fastembed `bge-small-en-v1.5` (ONNX, CPU) with FAISS inner product. BM25 for exact terms. Reciprocal rank fusion. A table, figure or equation named in the question is put first. The index is cached with the SHA-256 of the PDF and of the figure descriptions, the model name and a pipeline version; it is rebuilt if any of these changes or the saved files are broken or disagree (row count, recorded vector shape, the embedding model's vector width, values that are not numbers). |
| `app/llm.py` | Call the model | Groq or Gemini over HTTP (httpx). JSON output, temperature 0. Two retries on 429/5xx/network errors. A wrong key gives a clear error. The provider's reply is checked before use (no `choices` or `candidates`, empty text, or text that is not a JSON object are errors). |
| `app/rag.py` | Build the prompt and turn the model's JSON into the response | Numbered excerpts with type, label, section and page(s), with a marker where a new page starts. The reply is validated with pydantic; an in-book answer must cite real excerpts; one repair attempt. Sources come from `used`; inside a page-spanning chunk the page is the clear best word match with the answer, a second page the model also names is kept when a sentence uses words printed only there, and the model's page breaks a close call. Braces left after filling the placeholders make the reply unusable. Excerpt numbers the model writes ("[4]") are removed only when every number in the bracket is a real excerpt number, so "[0, 1]" stays. `true_instead` is added only when the cited excerpts support it (or those and one more excerpt the model was shown, which is then cited) and, for a table, the cells it names agree with it; a "No" answer from a table with no alternative gets one follow-up call for it. Token counts add up over every call. |
| `app/calculator.py` | Do the arithmetic | Python `ast` with a whitelist (numbers, + − × ÷ power, brackets, one-argument exp/log/sqrt/abs). Anything else is rejected, not executed. Arithmetic in decimal with 50 significant digits: every number is used exactly as written, because its digits are read from the expression text (the parser has already rounded it to a float); `0.1 + 0.2 - 0.3` is exactly 0, and no result is changed afterwards. Floats are used only for display. Numbers stay within a float's range and exponents within 100, so a huge number fails at once. Domain errors, overflow, infinite or complex results raise `CalcError`. `25%` is 0.25. Results below 0.01 keep four significant digits and below 0.000001 use scientific notation; only an exact zero is shown as 0. |
| `app/main.py` | HTTP API | `POST /ask`, `GET /health`, `GET /stats`, `GET /` (web page). 400 for bad input, 503 for model or book problems, 500 with a short message for anything unexpected. |

## Data shapes

### Chunk (`data/processed/chunks.json`)

```json
{"id": 100, "type": "figure", "section": "7.1 Decision Trees", "chapter": "Chapter 7: Trees, Ensembles and Support Vector Machines",
 "page": 33, "pages": [33], "label": "Figure 7.1.1",
 "text": "Figure 7.1.1. A two-level decision tree ... \nDescription of the figure: ... \nWords printed inside the figure: ...",
 "search_text": "Chapter 7 ... | 7.1 Decision Trees\n..."}
```

A text chunk that runs over a page break also has `"extra": {"page_starts": [[33, 0], [34, 649]]}` (chunk 101, section 7.1): its text from character 649 on is printed on page 34.

### Model reply

Asked for in the system prompt and checked by the `Reply` schema in `app/rag.py`:
```json
{"in_book": true,
 "answer": "The model predicts {price} thousand dollars (${price_usd}).",
 "true_instead": "",
 "calculations": [{"name": "price", "expression": "40 + 2.1*70 - 1.5*5", "unit": "thousand dollars"},
                  {"name": "price_usd", "expression": "(40 + 2.1*70 - 1.5*5) * 1000", "unit": "dollars"}],
 "used": [{"excerpt": 1, "page": 16}]}
```

| Field | Check |
|---|---|
| `in_book` | required, a real boolean |
| `answer` | text; must not be empty when `in_book` is true |
| `true_instead` | text, default empty; added to the answer only if it is a full sentence (three or more content words) with at least one word the answer lacks, and supported by the cited excerpts, or by them and one more excerpt the model was shown (that excerpt is then cited) |
| `calculations` | list of `{name, expression, unit}`; every expression must evaluate; every `{name}` in the answer must have one |
| `used` | list of excerpt numbers or `{excerpt, page}` objects; at least one must be a real excerpt (1 to 6) |

### API response

```json
{"answer": "The model predicts 179.5 thousand dollars ($179,500).\n\nWorking (calculated in Python): price: 40 + 2.1 × 70 − 1.5 × 5 = 179.5 thousand dollars; price usd: (40 + 2.1 × 70 − 1.5 × 5) × 1000 = 179,500 dollars.",
 "sources": [{"section": "3.2 Fitting by Least Squares", "page": 16, "type": "text", "label": ""}]}
```

## Why these choices

- PyMuPDF instead of pdfplumber or pypdf. It gives spans with font, size and position, which the table, caption and heading rules need. pdfplumber dropped spaces on this LaTeX file.
- Custom table rebuilding instead of `find_tables()`. The tables have no vertical lines, so cell borders cannot be detected. Word positions are reliable in a LaTeX document.
- Committed figure descriptions instead of a vision model at run time. The figures do not change, so describing them once is cheaper, faster and repeatable. The task allows it.
- Hybrid search. Embeddings are weak at exact tokens such as "0.45", "k-NN" and "AUC", and BM25 misses paraphrases. Fusion is simple and has no weights to tune.
- fastembed instead of sentence-transformers. It is the same kind of model without PyTorch: a smaller install and faster start.
- The model writes expressions and Python calculates. Language models make arithmetic slips. A whitelisted AST calculator is exact and safe to run on model output.
- Checking the reply instead of trusting it. A model can return valid JSON that is still wrong in shape, cites nothing, or names a calculation it did not write. Each of these is caught and either repaired once or reported, so a citation or number is never invented by the code.
- Two "I don't know" checks. A cheap similarity threshold catches questions that have nothing to do with the book without spending a model call. The model's `in_book` flag catches near-topic questions the book does not answer.

## Limits

See "What doesn't work well" in `README.md`.
