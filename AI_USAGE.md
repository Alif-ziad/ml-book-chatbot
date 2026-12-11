# AI usage

## Tools I used and what for

| Tool | Used for |
|---|---|
| Claude Code (Anthropic, model Claude Opus 5.5), in the terminal | Reading the task and the book. Looking at how PyMuPDF sees the pages (fonts, positions, captions). Writing most of the code, the tests and the evaluation script. Drafting the figure descriptions. Drafting README, ARCHITECTURE and TEST_REPORT. |
| Groq / Gemini (the chatbot's own model) | Only at run time, to write the answers from the retrieved excerpts. Not used to write the project. |
| ChatGPT (OpenAI) | Audits of the repository. `TEST_REPORT.md` calls them the Codex audits. The first was of the finished repository (commit `3c53904`, 10 Dec). It produced a checklist of fixes (wrong pages for facts on the second page of a chunk, calculator failures that gave HTTP 500, model replies that were not checked, a citation fallback, a cache that ignored edited figure descriptions, two broken regexes, weak evaluation). |
| Claude Code, again | Making the fixes on that checklist (10-11 Dec), adding the regression tests in `tests/test_checks.py`, the 16 new test questions, and re-running the evaluation. |
| Claude Code, second audit (11 Dec) | A re-check of commit `c7d11af` from a fresh clone. It found that a whole number too large for a float gave HTTP 500, and that the docs overstated how often the follow-up call had run. Both fixed in `079d2c0`. |
| ChatGPT, second audit (11 Dec) | A re-audit of `c7d11af` with an updated checklist: an answer with facts from both pages of a chunk lost its second page, a cache with the wrong vector width was accepted, a malformed placeholder (`{price-usd}`) passed, and the support check accepted a table sentence that gave a property to the wrong method. |
| Claude Code, after the second audits | Fixing those four, plus whole-number percentages and token counts that missed the repair and follow-up calls; 22 more offline tests; a live check of the follow-up call; a final 41-question run on Gemini. |
| Claude Code, third audit (11 Dec) | A re-audit of `1c72456`. It found that nested powers could keep the server busy for minutes, intervals such as `[0, 1]` were deleted from answers, very small results were shown as 0, two problems in the token statistics, and that the table check had been tested on one table only. All fixed except the table check's limits, which are now documented and kept as 7 `xfail` tests; 31 more offline tests; 8 live answers on Gemini. |
| Claude Code, fourth audit (11 Dec) | A re-audit of `aae2e79`: a fresh clone, 164 answers on 16 threads, the test questions against the book, the figure descriptions. It found four stale sentences in the docs, a broken character in a question that gave HTTP 500 instead of 400, and two lines in `app/extract.py` that had lost their line breaks. All three fixed. |
| ChatGPT, audit of `ed89a46` (11 Dec) | Found that results smaller than 0.000000001 were still shown as 0 (the sigmoid at z = −25), and asked for checks on the demo model (Groq), for every C9 attempt to be kept, and for each run to name its code and model. |
| Claude Code, after that audit | Fixed the number display (`75772f7`), ran the four task examples and C9 on Groq, and added a table of which code and model each run used. |
| ChatGPT, audit of `f30b8f2` (11 Dec) | Found that the cleanup rule from `75772f7` set real small differences to 0: `(1099511627776.5 - 1099511627776)*1000` gave 0, not 500. |
| Claude Code, after that audit | Made the calculator work in decimal (`51726dc`), so no cleanup rule is needed; new direct and API tests; all saved calculations and 10,000 random expressions compared with the old calculator. |
| ChatGPT, audit of `1eddc8d` (11 Dec) | Found that the decimal calculator still read numbers from the parser's floats, so `0.10000000000000001` was already 0.1; also three inaccurate sentences about the runs and the calculator in the docs. |
| Claude Code, after that audit | Read each number's digits from the expression text (`ed1a239`), five new tests, ChatGPT's reproduction script re-run, the docs corrected. |
| Claude Code, full re-run (11 Dec) | All 41 questions on Gemini with `eb633a1`: 40 of 41. A4 lost its lasso sentence to a rule from an earlier fix; fixed in `ebb6396` with two new offline tests, then A4 five more times and all 41 questions again. |
| Claude Code, wording pass (11 Dec) | Edited `README.md`, `ARCHITECTURE.md`, `TEST_REPORT.md` and this file for plainer wording, following Wikipedia's "Signs of AI writing" list: bold labels removed, label lines turned into headings, some list items rewritten as sentences. No facts, numbers, results or TODO notes were changed. |
| ChatGPT, audit of `feabbe1` (11 Dec) | Found no new code problem. Found that `TEST_REPORT.md` still named `619a6f8` as the code of the last live runs and said A4, B5 and C9 got Groq's quota message, when only A4 was asked. Claude Code corrected the report and the README sentence. |
| Claude Code, Groq check (11 Dec) | Ran A4, B5 and C9 on Groq with `ed1a239`: B5 right, A4 without lasso, C9 a quota error. Found that the support check dropped a true sentence taken from an excerpt the answer had not cited; fixed in `19a3e24` with two tests. Asked again with `19a3e24`: A4 right, C9 a quota error again. |
| Claude Code, final notes (11 Dec) | At my request, filled the last open notes in this file and `TEST_REPORT.md` with what I did, and changed "I" to "Claude Code" in README and TEST_REPORT where Claude Code had done the work. |
| Claude Code, after the web-page test (11 Dec) | A3 on Groq failed because the model used an earlier calculation's name (`pred * 1000`). Claude Code made the calculator put that calculation's expression in its place; two tests. |

## Which parts AI wrote, and which I wrote or changed

### Written by AI (Claude Code)

- `app/` (extract, chunks, retrieval, llm, calculator, rag, main), `scripts/` and `tests/`.
- `data/figure_descriptions.json`: Claude looked at each figure image rendered from the PDF, described it, and compared the description with the PDF page.
- The first drafts of `README.md`, `ARCHITECTURE.md`, `TEST_REPORT.md` and this file.

### Written or changed by me

- I created the free Groq and Gemini API keys and put them in `.env`. They are not in the repository.
- I approved the plan before the build started, and made the repository public after NidusLab's email said it must be public.
- I had ChatGPT audit the repository six times. I read each list of problems and decided which ones needed a fix. Claude Code changed the code only after I approved a fix, and I asked for the tests to be run again after the fixes.
- I asked for the documents to be rewritten in plainer words. The wording is still mostly Claude Code's.
- I tested the chatbot on its web page before recording, and found the house-price failure described below.
- I recorded the demo video with Groq on a second computer, set up from the public repository, and checked its answers against the PDF.

## One AI idea that was rejected

- sentence-transformers (PyTorch) for embeddings. The first plan used sentence-transformers. On my machine it failed with an import error against the installed `transformers` package, and it pulls in PyTorch, which is a very large install for a 48-page book. It was replaced by fastembed, which runs the same kind of model (bge-small) on ONNX without PyTorch. That also suits my slow internet connection.
- PyMuPDF's built-in `find_tables()`. The book's tables have only horizontal lines and no cell borders, so this method has nothing to detect cells with. The tables are rebuilt from the positions of the words instead.

## One AI mistake I caught

While testing the web page before recording, I asked the house-price question from the task and got an error instead of an answer. The model had split the sum into two calculations and written the second one as `pred * 1000`, using the name of the first result. The calculator only accepts numbers, so it refused, and the model made the same mistake in its corrected reply, so the API returned an error. The offline tests had not caught this, because the fake model in the tests never used a name. Claude Code fixed it in `d52a32c`: an earlier calculation's name is now replaced by its expression in brackets, so the working shows `(40 + 2.1 × 70 − 1.5 × 5) × 1000 = 179,500`. The same question worked in the demo video.

## Other AI mistakes found during the build

The first table extractor lost two tables and the sigmoid formula. The AI's first version stopped reading a table at the first line in normal body-size font. Two tables are printed in body-size font: Table 1.2.1 (the toy housing data) and Table 5.3.1 (the confusion matrix). Both came out empty. The same rule let Table 5.3.2 swallow the heading of the "Worked Example" box below it. In the same run, the sigmoid equation (4.1.1) came out as just `sigmoid(z) =`: its fraction is printed on two stacked lines, and the code expected the numerator on the "=" line.

This was caught by printing every table and equation (`scripts/show_extraction.py`) before building the rest, as the task suggests. It was fixed in two places:
- A table now ends at wide body text, a box heading or a large gap.
- A stacked fraction is detected by its two overlapping lines.

`tests/test_app.py` now checks that all 15 tables, 18 figures and 4 equations are found, and checks the cells of Table A.1.1 and the sigmoid formula.

Another real one: an out-of-date model name. The AI set `gemini-2.5-flash` as the default Gemini model. The first real test returned HTTP 404: "This model ... is no longer available to new users". The AI's knowledge of model names was out of date. Claude Code listed the models my key can use through the API and switched to `gemini-3.5-flash`. That model's free tier then allowed only 20 requests a day, so the default is now `gemini-3.5-flash-lite`.

### Mistakes found by ChatGPT's audit (10 Dec) and fixed by Claude Code

- Two regexes contained a real backspace character instead of `\b`. A shell command that wrote the file turned `\b` into a control character. One regex could never match. Fixing them changed none of the 304 extracted blocks, so it had no effect on answers, but `tests/test_checks.py` now checks that `app/extract.py` has no control characters.
- Wrong page for facts on the second page of a chunk. Eight chunks run over a page break, and every one was cited by its first page. "What is information gain?" was cited on page 33, but the definition is on page 34. Chunks now record where each page starts.
- A reply with no valid citation was given excerpt 1 as its source, and some malformed replies or failed calculations (`sqrt(-1)`) gave a bare HTTP 500. Replies are now checked with a schema and repaired once or refused.

### Mistakes found by the second audits (11 Dec) and fixed by Claude Code

- An answer with facts from both pages of a chunk cited only one. The page rule added in the first fix round picked one page for the whole answer, so a second page that the model had named correctly was dropped. A second page is now kept when a sentence uses words printed only there.
- The support check accepted "Ordinary least squares sets weights exactly to zero." All its words are in Table 3.5.1, but the table says "no" for that cell. The check now looks up the table cells a sentence names.
- The follow-up call had never worked live. Its one live run hit Groq's quota. Called directly on Gemini, it replied only "Lasso", too short to add. Its prompt now asks for a full sentence, and 5 of 5 live calls then worked.

### Mistakes found by the third audit (11 Dec), in Claude Code's own earlier fixes

- The overflow fix covered one case, not the cause. `99999**99` was fixed, but nested powers were still worked out as whole numbers with millions of digits. The calculator then worked in floats (now in decimal; see below).
- The table check was described as more general than it was tested. It was built and tested on Table 3.5.1 only. On 24 sentences about seven tables it accepted 6 of the 17 false ones and dropped 1 of the 7 true ones. The README now says so, and the cases are kept as `xfail` tests.

### Mistake found by ChatGPT's audit of `ed89a46`

Claude Code's fix for small results (in `aae2e79`) still rounded anything below 0.000000001 to 0, so the sigmoid at z = −25 was shown as 0. Fixed in `75772f7`.

### Mistake found by the full re-run of `eb633a1` (11 Dec)

A rule Claude Code added in the second fix round dropped a right sentence. To keep a bare "Lasso" out of answers, the added sentence had to bring two words that the answer did not have. In A4 (a task example) the answer already said "rarely sets any weight exactly to zero", so "Lasso sets weights exactly to zero." brought only one ("lasso") and was dropped without a log line. The answer said ridge does not set weights to zero but never named lasso. Fixed in `ebb6396`: a full sentence (three or more content words) with one new word is enough, and a skipped sentence is logged.

### Mistake found by ChatGPT's audit of `f30b8f2`

Claude Code's fix in `75772f7` hid float noise by setting any sum or difference below a millionth of a millionth of its numbers to 0. That also erased real differences, such as 1099511627776.5 − 1099511627776 = 0.5, before later steps used them. It treated the symptom: the noise came from reading 0.1 as a binary fraction. Fixed in `51726dc` by calculating in decimal, which removes the noise at its source.

### Mistake found by ChatGPT's audit of `1eddc8d`

The decimal fix itself was incomplete. Claude Code read each number back from the float that Python's parser had already made of it, so digits beyond a float's precision were lost before the decimal arithmetic started, while the docs said every number was used exactly as written. Also, README called the interrupted fourth run a full run on the submitted code. Fixed in `ed1a239` and the docs.

### Mistake found by the Groq check of A4, B5 and C9 (11 Dec)

The support check Claude Code wrote compared an added sentence only with the excerpts the answer cited. On Groq, A4's follow-up gave a true sentence quoted from an excerpt the model was shown but the answer did not cite, and the check dropped it, so A4 again did not name lasso. Fixed in `19a3e24`: one more excerpt may back the sentence, and it is then cited.
