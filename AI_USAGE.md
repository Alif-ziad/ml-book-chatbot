# AI usage

> TODO (Alif): read every line, change anything that is not exactly what happened, fill the TODO parts, then delete this note.

## Tools I used and what for

| Tool | Used for |
|---|---|
| Claude Code (Anthropic, model Claude Opus 5.5), in the terminal | Reading the task and the book. Looking at how PyMuPDF sees the pages (fonts, positions, captions). Writing most of the code, the tests and the evaluation script. Drafting the figure descriptions. Drafting README, ARCHITECTURE and TEST_REPORT. |
| Groq / Gemini (the chatbot's own model) | Only at run time, to write the answers from the retrieved excerpts. Not used to write the project. |
| TODO (Alif): any other tool (ChatGPT, Copilot, ...) or "none" | |

## Which parts AI wrote, and which I wrote or changed

**Written by AI (Claude Code), then run and checked by me:**
- `app/` (extract, chunks, retrieval, llm, calculator, rag, main), `scripts/` and `tests/`.
- `data/figure_descriptions.json`: Claude looked at each figure image rendered from the PDF and described it. TODO (Alif): say whether you checked each description against the PDF yourself.
- The first drafts of `README.md`, `ARCHITECTURE.md` and `TEST_REPORT.md`.

**Written or changed by me:**
- TODO (Alif): for example, rewrote README and TEST_REPORT in my own words; chose the test questions in category X; changed Y in the prompt; decided Z.
- TODO (Alif): the decisions you made, for example Groq or Gemini, keeping the book PDF out of the public repo, which bonus parts to include.

## One AI idea I rejected

TODO (Alif): pick the one that is true for you, or write your own. Two that really happened in this build:
- **sentence-transformers (PyTorch) for embeddings.** The first plan used sentence-transformers. On my machine it failed with an import error against the installed `transformers` package, and it pulls in PyTorch, which is a very large install for a 48-page book. It was replaced by fastembed, which runs the same kind of model (bge-small) on ONNX without PyTorch.
- **PyMuPDF's built-in `find_tables()`.** The book's tables have only horizontal lines and no cell borders, so this method has nothing to detect cells with. The tables are rebuilt from the positions of the words instead.

## One AI mistake I caught

**The first table extractor lost two tables and the sigmoid formula.** The AI's first version stopped reading a table at the first line in normal body-size font. Two tables are printed in body-size font: Table 1.2.1 (the toy housing data) and Table 5.3.1 (the confusion matrix). Both came out empty. The same rule let Table 5.3.2 swallow the heading of the "Worked Example" box below it. In the same run, the sigmoid equation (4.1.1) came out as just `sigmoid(z) =`: its fraction is printed on two stacked lines, and the code expected the numerator on the "=" line.

This was caught by printing every table and equation (`scripts/show_extraction.py`) before building the rest, as the task suggests. It was fixed in two places:
- A table now ends at wide body text, a box heading or a large gap.
- A stacked fraction is detected by its two overlapping lines.

`tests/test_app.py` now checks that all 15 tables, 18 figures and 4 equations are found, and checks the cells of Table A.1.1 and the sigmoid formula.

**Another real one: an out-of-date model name.** The AI set `gemini-2.5-flash` as the default Gemini model. The first real test returned HTTP 404: "This model ... is no longer available to new users". The AI's knowledge of model names was out of date. I listed the models my key can use through the API and switched to `gemini-3.5-flash`. That model's free tier then allowed only 20 requests a day, so the default is now `gemini-3.5-flash-lite`.

TODO (Alif): if you caught a different mistake yourself while testing (a wrong answer, a wrong page), it is better to describe that one.
