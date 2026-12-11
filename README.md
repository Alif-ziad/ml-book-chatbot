# Machine Learning Essentials: a chatbot over one PDF book

A FastAPI service that answers questions about the 48-page book *Machine Learning Essentials*.
Answers come only from the book. Each answer lists the section, PDF page, content type and
table/figure number it used. When the book does not cover a question, the service says
"I don't know" and returns no sources.

```
POST /ask   {"question": "Which algorithms in the book do not scale well to big data?"}

{"answer": "k-nearest neighbours and kernel SVM are marked 'slow' for big data in Table A.1.1 ...",
 "sources": [{"section": "A.1 Algorithm Selection Guide", "page": 47, "type": "table", "label": "Table A.1.1"}]}
```

## How to run

You need Python 3.11+ and a free key for Groq (default model `openai/gpt-oss-120b`) or Google Gemini (default model `gemini-3.5-flash-lite`). Both were tested. After the fixes, Gemini completed three runs of all 41 test questions (41, 40 and 40 of 41, on earlier commits). A fourth run, on `619a6f8`, stopped when Gemini's daily quota ran out: 25 of the 25 questions it reached were right. The calculator was changed after that run. Apart from the Groq answers below, it was checked offline. Groq answered the four task examples and the hardest calculation (C9) with commit `75772f7`, until its free daily quota ran out again; with `ed1a239` it answered A1-A3 right before the quota ran out at A4, and in a later run B5 was right, A4 did not name lasso and C9 got a quota error. The cause of the A4 miss is fixed in `19a3e24`. With `19a3e24`, A4 named lasso on Groq, and C9 got a quota error once more (see `TEST_REPORT.md`).

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

# 1. Put the book at data/Machine_Learning_Essentials.pdf  (it is not in the repo; use the task's link)
# 2. Add your key
copy .env.example .env              # Linux/macOS: cp .env.example .env
#    then set LLM_PROVIDER=groq and GROQ_API_KEY=...   (or LLM_PROVIDER=gemini and GEMINI_API_KEY=...)

# 3. Build the index (about 20 seconds; the first run downloads a 65 MB embedding model)
python scripts/build_index.py

# 4. Start the API
uvicorn app.main:app --port 8000
```

Then:

- `http://127.0.0.1:8000/` is a small web page for asking questions.
- `http://127.0.0.1:8000/docs` is the Swagger page for `POST /ask`.
- `GET /health` shows whether the book is loaded, and `GET /stats` shows speed and token use of the questions answered so far (every model reply for a question counts: one that had to be corrected, even one that was not JSON, and the follow-up too).

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d "{\"question\": \"What does the decision tree decide for income above 40k and debt ratio 0.5?\"}"
```

The API rebuilds the index when it starts if the index is missing or does not match:
- the PDF (SHA-256);
- `data/figure_descriptions.json` (SHA-256), so after editing a description just restart the API (or run `scripts/build_index.py`);
- the embedding model or the pipeline version (raised whenever extraction or the chunk format changes);
- or when the saved files are broken or disagree: a different number of chunks and vectors, a vector shape other than the recorded one, a vector width other than what the embedding model produces, or a value that is not a number.

### Docker

```bash
docker build -t ml-book-chatbot .
# run from the project folder; use the full path of the folder (PowerShell: ${PWD}, cmd: %cd%)
docker run -p 8000:8000 --env-file .env -v "${PWD}/data/Machine_Learning_Essentials.pdf:/app/data/Machine_Learning_Essentials.pdf" ml-book-chatbot
# optional: add  -v "${PWD}/.cache:/app/.cache"  to reuse the downloaded embedding model
```

### Tests

- `python -m pytest -q` runs 155 tests (`tests/test_app.py`, `tests/test_checks.py`) with no API key: the model is replaced by a fake. 148 pass. The other 7 are marked `xfail`: they record sentences that the table check judges wrongly today (see "What doesn't work well"). The first run needs the internet once, to download the 65 MB embedding model.
- `python scripts/evaluate.py --out results_mine` runs the 41 test questions against the real model and writes `tests/results_mine.md`. Add `--via-http http://127.0.0.1:8000` to test a running server, `--only C2,C3 --repeat 5` to repeat questions (every attempt is kept), and `--resume` to continue a run that stopped on a quota error. Results are saved after every question.
- Saved runs (see `TEST_REPORT.md`):
  - `tests/results_groq.md` and `tests/results_gemini.md`: 10 Dec, the first 25 questions, before the fixes;
  - `tests/results_after_fixes_gemini*.md`, `tests/repeats_after_fixes_gemini*.md` and `tests/final_*_gemini.md`: after the first fixes;
  - `tests/results_after_fixes_groq.md`: stopped after one question when Groq's free daily quota ran out;
  - `tests/results_final_gemini.md`: all 41 questions after the second audits (11 Dec);
  - `tests/after_third_audit_*_gemini.md`: 5 questions and 3 repeats of C9 after the third audit (11 Dec);
  - `tests/follow_up_live_gemini.json`: live calls of the follow-up for "No" answers (`scripts/check_follow_up.py`);
  - `tests/results_submission_check_groq.md` and `tests/results_submission_c9_repeats_groq.md`: the four task examples and C9 on Groq with `75772f7` (11 Dec);
  - `tests/results_submission_after_literal_fix_groq.md`: A1-A3 right on Groq with `ed1a239`, then Groq's daily quota ran out at A4 (11 Dec);
  - `tests/results_demo_remaining_review_01.md`: A4, B5 and C9 on Groq with `ed1a239` (11 Dec): B5 right, A4 without lasso, C9 a quota error;
  - `tests/results_demo_after_fix_groq_01.md`: A4 and C9 on Groq with `19a3e24` (11 Dec): A4 right, C9 a quota error;
  - `tests/tiny_result_live_gemini.json`: the sigmoid at z = −25, a result of about 1.389e-11;
  - `tests/results_full_eb633a1_gemini.md`, `tests/results_full_ebb6396_gemini.md` and `tests/results_full_619a6f8_gemini.md`: the full re-runs of 11 Dec (the last stopped at question 26 on Gemini's daily quota);
  - `tests/a4_after_fix_gemini.json` and `tests/repeats_a4_b5_619a6f8_gemini.md`: A4 and B5 asked five times each after the fixes.

## Main choices

### Reading the PDF (PyMuPDF)

The first step was to print what the extractor saw on each page (`scripts/show_extraction.py`).
The book is made with LaTeX, and its layout is very regular:
- body text is about 10 pt, and section headings are about 14 pt;
- captions start with a bold "Table X.Y.Z." or "Figure X.Y.Z.";
- text inside figures and tables is smaller;
- every page has a running header at the top, which is removed.

pdfplumber ran many words together on this file (missing spaces), so the project uses PyMuPDF.

### Tables

The tables have only horizontal rules (booktabs), so PyMuPDF's `find_tables()` cannot find cell borders.
Each table is rebuilt from the positions of its words:
- Words on the same baseline form a row.
- The white gaps that no word crosses are the column gutters.
- A line whose cells all start in lower case is the wrapped end of the row above, so "Radial basis func-" + "tion" becomes "Radial basis function".

Each table becomes one chunk in Markdown, so it is never split. The caption, section and page stay attached.
For search, each row is also written as a sentence, for example
"Kernel SVM: Interpretability low; Needs scaling yes; Scales to big data slow".
`tests/test_app.py` checks that all 15 tables are found and that Table A.1.1 has the right cells.

### Figures

All 18 figures are vector drawings, not images, so there is nothing to OCR.
For each caption, the extractor:
- cuts out the drawing area above it;
- saves it as a PNG;
- keeps the words printed inside the figure (node labels, legends, axis titles).

The meaning of a plot or a tree is not in those words, though.
So `data/figure_descriptions.json` holds a written description of each figure, including the branch structure of the decision tree.
It is committed, so the chatbot needs no vision model at run time. (How the descriptions were made is in `AI_USAGE.md`.)
A figure chunk = caption + description + the words from the figure.

### Formulas

The four numbered equations are rebuilt as one line of plain text.
Stacked fractions become `(numerator) / (denominator)`, and small raised text becomes a power:
`sigmoid(z) = (1) / (1 + e^(−z))`. Each equation stays with the sentence that introduces it.

### Chunks

A chunk never crosses a section heading, so its section is always right.
- Definitions, worked examples, key ideas and chapter summaries are never cut, even when they run over a page break.
- A chunk never packs paragraphs from two pages. An ordinary paragraph is cut at a page break when a sentence ends there.
- When a box or a sentence does run over a page break (8 chunks), the chunk records where the next page's text starts. The cited page is the one whose text shares clearly the most words with the answer (at least twice as many as the other page). In testing, the model's own page choice was often wrong, and this word match was not. So "What is information gain?" cites page 34, where the definition is printed, although its chunk starts on page 33.
  - An answer can use facts from both pages, for example split and entropy (page 33) and "Gini is slightly faster to compute" (page 34). The second page is kept when the model names it too and one sentence of the answer uses words printed only on that page. So that answer cites pages 33 and 34, while "What is information gain?" still cites only page 34.
  - When no page is a clear winner, the page(s) the model names decide (the model sees a marker `[PDF page 34 starts here]`).
- Short neighbouring paragraphs in the same section are packed up to about 220 words.
- Tables and figures printed away from their section ("floats") get the section their number names, so Figure 5.3.1 is in 5.3.

### Search

It combines two methods:
- meaning-based search with `bge-small-en-v1.5` embeddings (fastembed, ONNX, no PyTorch) in FAISS;
- keyword search with BM25, for exact terms such as "k-NN", "0.45" and "AUC".

The two result lists are merged with reciprocal rank fusion.
If the question names "Table 3.5.1" or "Figure 7.1.1", that chunk is always included.

### Maths

The model is told never to calculate. Instead it returns the arithmetic as an expression, for example `40 + 2.1*70 - 1.5*5`.
Python evaluates it with a small AST-based calculator that only allows numbers, operators and the one-argument functions exp, log, sqrt and abs. `25%` is read as 0.25. The arithmetic is done in decimal with 50 significant digits, and every number is used exactly as written: its digits are read from the expression text, because Python's parser has already rounded `0.10000000000000001` to the float 0.1. So `0.1 + 0.2 - 0.3` is exactly 0, `1099511627776.0001 - 1099511627776` is exactly 0.0001, and no result is changed afterwards. Only a division, root, power or exp/log that does not come out exactly, or a number written with more than 50 significant digits, is rounded, at the 50th digit (so `1/3*3 - 1` gives -1e-50, not 0). Floats are used only to show the result. Numbers are limited to the range of a float (about 1e308) and exponents to 100, so a huge number such as `(((10**100)**100)**100)**100` fails at once with "too large". Results are shown with four decimals, with four significant digits below 0.01, and in scientific notation below 0.000001 (the sigmoid at z = −25 is 1.389e-11). Only an exact 0 is shown as 0.
The answer then shows the working: `40 + 2.1 × 70 − 1.5 × 5 = 179.5`, and money in thousands is also given in dollars ($179,500).
A calculation that fails (division by zero, sqrt of a negative number, overflow, a result that is not a finite real number) or a `{placeholder}` with no calculation, or braces left in the answer that are not a valid placeholder (`{price-usd}`), is never filled with a number the model wrote itself: the model is asked once more, and if it fails again the API returns a clear 503.

### Not in the book and false premises

There are two checks:
1. If no excerpt is even close to the question (cosine similarity below 0.45), the service answers "I don't know" without calling the model.
2. Otherwise the model must set `in_book: false` when the excerpts do not answer the question, including when the topic is in the book but the detail asked for is not (for example a library's default setting or the random seed behind a figure).

In the tests, check 1 rarely triggers: most off-topic questions still score above 0.45, so in practice the model's `in_book` decides.

The model is also told to correct a false premise first, and to fill a field `true_instead` with what the book says is true instead. That sentence is added to the answer only if:
- it is a full sentence (at least three content words, so a bare "Lasso" is not added) with at least one word the answer does not already have;
- most of its words appear in the excerpts the model cited, or in those and one more excerpt the model was shown, which is then cited too;
- for a cited table, it does not contradict the cells whose row and column it names. When the extra excerpt is needed, this holds for every table the model was shown. Table 3.5.1 has "no" under ordinary least squares for "Sets weights exactly to zero", so "Ordinary least squares sets weights exactly to zero" is dropped although all its words are in the table.

This is a check on words and table cells, not proof that the sentence is true. It misses some false sentences (see "What doesn't work well"). Example (Gemini, which filled the field itself): "No, ridge regression does not set weights to exactly zero. Lasso sets weights exactly to zero."

If an answer starts with "No", cites a table and leaves the field empty, the model gets one short follow-up question: name what in the excerpts does have the property, in one full sentence. The reply goes through the same checks. Live record:
- in the tests of 10 December it ran once, on Groq, and that call hit Groq's free quota, so the answer had no alternative;
- on 11 December it was called directly on Gemini. With the first wording Gemini replied only "Lasso", which is too short to add. After the prompt was changed to ask for a full sentence, 5 of 5 calls gave a sentence such as "Lasso sets weights exactly to zero.", and each was added (`tests/follow_up_live_gemini.json`);
- in the full run with `eb633a1` the same right sentence was dropped for A4: the answer already said "rarely sets any weight exactly to zero", so the sentence added only one new word ("lasso"), and the rule then needed two. Fixed in `ebb6396` (one new word in a full sentence is enough). After the fix, A4 named lasso in 5 of 5 answers over HTTP on Gemini (`tests/a4_after_fix_gemini.json`).
- on Groq with `ed1a239`, A4's follow-up gave a true sentence quoted from the p. 18 lasso paragraph. The model had been shown that excerpt, but the answer did not cite it, so the check dropped the sentence. Fixed in `19a3e24`: one more excerpt the model was shown may back the sentence, and it is then cited. Asked again with `19a3e24`, Groq wrote a shorter sentence ("Lasso regression tends to drive many weights to exactly zero.") that the cited excerpts already backed, so it was added under the old rule; the new rule has been tested offline only.

### Checking the model's reply

Valid JSON is not enough. The reply is checked against a pydantic schema (`in_book` must be a real true/false, `used` a list of excerpt numbers, `calculations` a list of name/expression objects). An answer from the book must cite at least one excerpt that the model was actually given; there is no fallback that cites excerpt 1. A reply that fails a check is sent back once with the reason; a second failure gives a clear 503.

### Labels

`label` is the table or figure number, or an empty string. Equation numbers are used for search but not shown.

### Errors

- An empty, missing, non-text or too-long question gets HTTP 400 with a clear message.
- A model that is down, rate-limited or given a wrong key gets HTTP 503 (after two retries). So does a reply that is still unusable after one correction.
- An unexpected error gives HTTP 500 with a short message; the details go to the server log.
- A missing or unreadable PDF does not crash the server: `/health` and `/ask` explain what is wrong.

## What doesn't work well

- Figure answers depend on the written descriptions. A new book would need new ones. Values read off a plot ("about 0.17") are approximate.
- The layout rules are tuned to this book. They rely on its font sizes, caption style and margins, so another PDF may need new numbers in `app/extract.py`. Three compound words that are broken over two lines lose their hyphen ("two-dimensional" becomes "twodimensional", also "gradient-descent" and "seventy-five"); the other 37 broken words are joined correctly.
- Page choice inside a chunk that runs over a page break uses word overlap. If a fact's words are spread evenly over both pages, both pages can be cited. An answer with facts from both pages cites both only when the model names both pages.
- The check on the added "true instead" sentence works on words and table cells. It was built on Table 3.5.1, where all 11 test sentences are judged right. On 24 sentences about seven tables, it judged 17 right. It accepted 6 false sentences and dropped 1 true one. Examples:
  - "Linear regression is slow to scale to big data" is accepted: Table A.1.1 says "yes", and a "yes" cell is only checked for the word "not";
  - "The tanh output range is 0 to 1" is accepted: the cell "−1 to 1" loses its sign when compared;
  - sentences that do not name the row and the column ("Batch gradient descent is noisy", "OLS sets ...") are not checked against the table at all;
  - sentences about a text excerpt are only checked for words.

  The 7 cases are kept in `tests/test_checks.py` as `xfail`. In practice this sentence is rarely needed: in the final run Gemini always wrote the right one itself, and the follow-up never ran.
- Multi-step calculations sometimes fail. The model sometimes writes `round()` or a name (`ill * 0.95`) instead of numbers. The calculator refuses both, and the model is asked once more. If the second reply fails too, the answer is a clear 503 instead of an unchecked number. On 11 Dec the hardest question (C9, the medical test with 2% instead of 1%) needed the second reply in every answer: 5 on Gemini and 3 on Groq. Seven then had the right number (one of them with a garbled aside written by the model), and one failed with a 503 (see `TEST_REPORT.md`).
- The 0.45 "I don't know" threshold was set by hand and rarely triggers. Questions close to the book's topics but not covered (for example PPO, XGBoost's missing-value handling, a library default) depend on the model refusing.
- Answers vary between runs even at temperature 0. The test report keeps every attempt of the repeated questions.
- Groq's free tier also limits tokens per day for `openai/gpt-oss-120b`. One question uses about 2,000 to 4,000 tokens, and on 10 Dec a day of test runs used the limit up (Groq then asked for waits of 9 to 19 minutes per question). On 11 Dec, at about 3 AM, it ran out again after 7 questions. Gemini's flash-lite tier often answers "service unavailable" at busy times; the API retries twice.
- There is no chat history. Every question is answered on its own, so "and what about lasso?" does not work.
- The confusion-matrix table (5.3.1) has a two-level header that comes out flattened. Its cells still read correctly.
- Free-tier limits are tight. On my key, Gemini's free tier allowed only 20 requests a day for `gemini-3.5-flash`, so the default Gemini model is `gemini-3.5-flash-lite`, which has its own quota. On Groq, `openai/gpt-oss-120b` allows 1,000 requests a day but only 8,000 tokens a minute (about 3 to 4 questions a minute). When a daily quota runs out, the API now returns a clear 503 instead of retrying. The evaluation script waits between questions.

Test results and three mistakes with their causes are in `TEST_REPORT.md`. The design is in `ARCHITECTURE.md`.

## Project layout

```
app/
  extract.py      PDF -> ordered blocks (text, table, figure, formula) with section and page
  chunks.py       blocks -> chunks; table rows as sentences; figure descriptions added
  retrieval.py    fastembed + FAISS + BM25, fused; builds and caches the index
  llm.py          Groq / Gemini calls (JSON mode, temperature 0, retries)
  calculator.py   safe arithmetic for the model's expressions
  rag.py          prompt, reply checks (pydantic), one repair attempt, "I don't know", calculations, sources and pages
  main.py         FastAPI: /ask, /health, /stats, web page
data/figure_descriptions.json   one description per figure
scripts/        build_index.py, show_extraction.py, evaluate.py, check_follow_up.py
tests/          test_app.py and test_checks.py (offline), questions.json (41 questions with reference answers), saved results
```
