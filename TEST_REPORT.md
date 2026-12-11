# Test report

> TODO (Alif): the task asks for this report in your own words. Re-read the answers in `tests/`, rewrite this text in your own words, then delete this note.

## How I tested

- 41 questions in `tests/questions.json`. Every question has a reference answer and the source it should cite.

  | Type | Questions |
  |---|---|
  | Text | 8 |
  | Table | 7 |
  | Figure | 9 |
  | Calculation | 10 |
  | Not in the book | 7 |

  They include:
  - the four examples from the task, word for word (A1-A4);
  - three facts printed on the second page of a chunk that runs over a page break (P1-P3);
  - three loan-tree boundary cases: income exactly 40k with and without a guarantor, debt ratio exactly 0.45 (D1-D3);
  - four calculations with numbers the book does not print (C6-C9);
  - two questions whose topic is in the book but whose detail is not: the random seed behind Figure 3.3.1 and scikit-learn's default number of trees (N6-N7). I checked that the book gives neither.
- `scripts/evaluate.py` sends every question to the running API over HTTP (or, without `--via-http`, straight to the Python code) and checks two things automatically:
  - that the key words or numbers appear in the answer, and no listed wrong phrase does. This catches answers such as "It is false that k-NN and kernel SVM are slow". For not-in-book questions the answer must be "I don't know" with no sources.
  - that one returned source has the expected page and label on the same entry.
- Every answer was also read against its reference answer. These judgments are kept apart from the automatic ones, in `tests/*_manual.json`, and shown in the "Manual" column. TODO (Alif): the manual judgments were made by Claude Code during the fix round; check them yourself.
- Questions that failed before were asked 3 to 5 more times. Every attempt is kept, including failures.
- `python -m pytest -q` runs 155 offline tests with a fake model: 148 pass, and 7 are marked `xfail` (known misses of the table check, see below). They cover:
  - the pages cited for page-spanning chunks, including an answer with facts from both pages;
  - calculator failures, very large numbers (also nested powers), percentages, very small results (never shown as 0), small real differences (never set to 0) and numbers with more digits than a float holds;
  - malformed model replies and provider replies, including braces that are not a valid placeholder;
  - excerpt numbers removed from the answer while intervals such as `[0, 1]` stay;
  - the check on the added "true instead" sentence: 11 sentences on Table 3.5.1, and 24 on seven tables, of which 7 are judged wrongly and kept as `xfail`; a full sentence that adds only one new word is kept, a bare name is not; a true sentence backed by one excerpt the answer did not cite is kept and that excerpt cited, unless a table the model was shown contradicts it;
  - index rebuilding after a figure description changes, and for broken caches (wrong vector width, values that are not numbers);
  - token counts over a corrected reply (also one that was not JSON) and the follow-up, and `/stats` with a cut-off log line;
  - the evaluator itself.

## Which code and model each run used

| When | Code | Model | Asked | Correct by hand |
|---|---|---|---|---|
| 10 Dec, afternoon | `3c53904` | Groq | the first 25 questions | 24 of 25 |
| 10 Dec, afternoon | `3c53904` | Gemini | the first 25 questions | 24 of 25 |
| 10 Dec, evening | fix round, before `c7d11af` | Gemini | 41 questions twice, with repeats | see "Results after the fixes" |
| 10 Dec, evening | `c7d11af` | Gemini | 10 calculations, then C9 three times | 13 of 13 |
| 10 Dec, evening | `c7d11af` | Groq | stopped after A1 (quota) | 1 of 1 |
| 11 Dec, about 0:40 | `1c72456` | Gemini | all 41 questions | 41 of 41 |
| 11 Dec, about 2:30 | `aae2e79` | Gemini | 5 questions, then C9 three times | 6 of 8 |
| 11 Dec, about 3:20 | `75772f7` | Groq | the four task examples and C9, then C9 three times | 7 of the 7 answered; then a quota error |
| 11 Dec, about 3:25 | `75772f7` | Gemini | the sigmoid at z = −25 | 1 of 1 |
| 11 Dec, 3:25-3:30 | `eb633a1` | Gemini | all 41 questions | 40 of 41 (A4 did not name lasso) |
| 11 Dec, 3:34 | `ebb6396` | Gemini | A4 five times | 5 of 5 |
| 11 Dec, 3:35-3:40 | `ebb6396` | Gemini | all 41 questions | 40 of 41 (B5 said "I don't know") |
| 11 Dec, about 3:42 | `619a6f8` | Gemini | A4 and B5 five times each | 10 of 10 |
| 11 Dec, 3:44-3:47 | `619a6f8` | Gemini | all 41 questions; Gemini's free daily quota ran out at the 26th | 25 of the 25 answered |
| 11 Dec, 4:35-4:36 | `ed1a239` | Groq | planned A1-A4, B5 and C9; asked A1-A4; Groq's daily token quota ran out at A4, so B5 and C9 were not asked | A1-A3 right; A4 got a quota error (not a completed run) |
| 11 Dec, 5:09-5:10 | `ed1a239` | Groq | A4, B5 and C9; Groq's quota ran out at C9 | B5 right; A4 without lasso (cause fixed in `19a3e24`); C9 got a quota error |
| 11 Dec, 5:27-5:29 | `19a3e24` | Groq | A4 and C9; Groq's quota ran out at C9 | A4 right (lasso named); C9 got a quota error |

The current code is `19a3e24`. It differs from `ed1a239` only in when an added "true instead" sentence is accepted (see "Groq check of A4, B5 and C9" below). Its only live run is the last row: A4 right, then a quota error at C9. `ed1a239` has the two Groq runs in the last two rows: A1-A3 right, then a quota error at A4; later B5 right, A4 without lasso and a quota error at C9. There is no full 41-question run of either, and C9 has not been answered on Groq with either. The last full-suite attempt was on Gemini with `619a6f8`. It stopped at question 26 (C1) on Gemini's daily quota, so C1-C9 and N1-N7 were last asked on `ebb6396`. The only change between `ebb6396` and `619a6f8` is the word-form check in "Full re-runs" below, which does not touch calculations or "I don't know". `ed1a239` differs from `619a6f8` only in the calculator (see "Codex audit of `f30b8f2`" and "Codex audit of `1eddc8d`"), which was otherwise checked offline: all 199 worked calculations in the saved answers (197 from earlier runs and 2 from the Groq run) show the same numbers with it.

## Groq check of A4, B5 and C9 (11 December 2026, 5:09 AM)

Asked over HTTP on Groq with `ed1a239` (`tests/results_demo_remaining_review_01.md`, judgments in its `_manual.json`):

- B5 was right. It corrected the false premise: k-NN does need feature scaling (p. 30).
- A4 was partly right: "No, ridge regression does not set weights exactly to zero", with Table 3.5.1, p. 18, but it did not say that lasso does. Counted as wrong, as in earlier runs.
- C9 got Groq's quota error (HTTP 503, "about 13 minutes"), and the run stopped there.

Why A4 lost lasso: the follow-up call worked. Groq gave a true sentence that quotes the book, "Lasso regression sets weights exactly to zero ... tends to drive many weights to exactly zero". The quote is from the p. 18 lasso paragraph, excerpt 3 of the 6 the model was shown. The answer cited only excerpts 1 and 2 (Table 3.5.1 and the p. 17 text), and the support check read only those, so 6 of the sentence's 11 content words were found, below the 0.6 needed, and the sentence was dropped.

Fix (commit `19a3e24`): when the cited excerpts do not back the sentence, one more excerpt the model was shown may, and it is then added to the sources (here the p. 18 text). The sentence must not contradict any table the model was shown, cited or not. Two new tests: the live case, which fails on `ed1a239` and passes now; and "Ordinary least squares tends to drive many weights to exactly zero.", which the lasso paragraph's words would back but Table 3.5.1 contradicts, and which is still dropped. All offline tests: 146 pass, 7 `xfail`. The cost: a sentence may now take its words from one more excerpt, so the word check is a little easier to pass. Asked again with `19a3e24` at 5:27 (`tests/results_demo_after_fix_groq_01.md`): A4 was right. The follow-up gave "Lasso regression tends to drive many weights to exactly zero.", and 5 of its 8 content words are in the cited excerpts, so it was added under the old rule; the new rule was not needed, and it has been tested offline only. The answer took 93 seconds, because the follow-up call got Groq's per-minute limit (HTTP 429) twice before it went through. C9 then got Groq's quota error ("about 18 minutes").

## Codex audit of `1eddc8d` (11 December 2026, about 4:20 AM)

Codex found that the decimal fix was incomplete. Python's parser turns every decimal number into a binary float before the calculator sees it, and the calculator then read the number back from that float. So the digits the model wrote could already be lost: `0.10000000000000001` had become 0.1, and `1099511627776.0001` had become 1099511627776.0.
- `(0.10000000000000001 - 0.1)*10**17`, `(9007199254740992.1 - 9007199254740992)*10` and `(1099511627776.0001 - 1099511627776)*10000` gave 0 instead of 1;
- the update rule (Equation 2.3.1) with old weight 1099511627776.0001 and gradient 1099511627776 answered 0 instead of 0.0001, and with 0.10000000000000001 and 0.1 it answered 0 instead of 1e-17.

Fix (commit `ed1a239`): each number's digits are now read from the expression text (`ast.get_source_segment`), not from the float. The whitelist, whole numbers and limits are unchanged. Checks:
- five new tests (the three expressions, and the two update-rule questions through the API with fixed, correct expressions) fail on `1eddc8d` and pass now; all offline tests: 144 pass, 7 `xfail`;
- Codex's own reproduction script, run on `ed1a239` in a separate folder (its evidence file was left as it was): every expected value matches, the three update-rule questions answer 0.5, 0.0001 and 1e-17, the 197 saved calculations show the same numbers, and the input, missing-book, cache and retrieval checks (33 of 33) pass;
- no live model calls were made for the fix itself.

Live check on Groq, the demo model, with `ed1a239` (4:35 AM): A1, A2 and A3 were right; then Groq's free daily token quota ran out at A4 (HTTP 503 with a clear message), and B5 and C9 were not asked (`tests/results_submission_after_literal_fix_groq.md`). A2 is right but terse ("No, the loan would be rejected.", without the path through the tree). A3's first reply was corrected once: it used a name (`price*1000`), which the calculator refuses. The model then typed "$179500" in the answer without a comma; the working shows 179,500.

Groq's free tier for this model allows 1,000 requests and 200,000 tokens a day (8,000 a minute). A question uses about 2,300 tokens, or 5,000-6,500 when the reply is corrected or a follow-up runs. The daily tokens seem to come back gradually: after the quota ran out at 3:21, about 10,000 tokens (three questions) were available again at 4:35.

## Codex audit of `f30b8f2` (11 December 2026, about 4 AM)

Codex found that the fix in `75772f7` went too far. To hide float noise (`0.1 + 0.2 - 0.3` gives 0.0000000000000000555), any sum or difference smaller than a millionth of a millionth of its numbers was set to 0. Real differences can be that small:
- `(1099511627776.5 - 1099511627776)*1000` gave 0 instead of 500;
- `((2**20 + 2**(-20)) - 2**20)*2**20` gave 0 instead of 1;
- the book's update rule (Equation 2.3.1) with old weight 1099511627776.5, learning rate 1 and gradient 1099511627776 answered 0 instead of 0.5.

Fix (commit `51726dc`): the rule is removed. The noise came from reading 0.1 as the nearest binary fraction, so the calculator now works in decimal (Python's `decimal` module, 50 significant digits) and was meant to read every number as it is written (it did not fully; see "Codex audit of `1eddc8d`"). `0.1 + 0.2 - 0.3` is then exactly 0 without any cleanup, the three examples give 500, 1 and 0.5, and no result is changed after it is calculated. What is left: a division, root, power or exp/log that does not come out exactly is rounded at the 50th digit, so `1/3*3 - 1` gives -1e-50, not 0. Floats are used only to show the result.

Checks:
- two new tests (the three expressions directly, and the update-rule question through the API with a fixed, correct expression) fail on `f30b8f2` and pass now; all offline tests: 139 pass, 7 `xfail`;
- tiny results are still shown, not 0: 1e-10, -1e-10, 1e-300, and the sigmoid at z = −25 (1.389e-11);
- all 197 worked calculations in the saved answers show the same numbers;
- 10,000 random expressions with book-like numbers: the same ones fail in both versions, and none is 0 in one version and not in the other; 52 differ in the 16th significant digit, where floats stop being exact;
- nested powers, overflow, division by zero, `sqrt(-1)`, `log(0)` and `(-1)**0.5` still give a calculation error at once.

No live model calls were made for this fix: Gemini's daily quota was used up, and Groq's is kept for the demo.

## Full re-runs (11 December 2026, 3:25-3:47)

After the Codex fixes, all 41 questions were asked again over HTTP on Gemini. This found one bug in Claude Code's own earlier code, and a second, smaller one in the first fix.

Run on `eb633a1`: 40 of 41. A4 ("Does ridge regression set weights to exactly zero?", a task example) answered "No, ridge regression does not set weights exactly to zero; according to Table 3.5.1, it rarely sets any weight exactly to zero." It did not name lasso. The follow-up call had worked and replied "Lasso sets weights exactly to zero.", and the cited table backs that sentence. But the rule for adding it asked for two words the answer did not already have. The answer already had "sets", "weight", "exactly" and "zero", so only "lasso" was new, and the sentence was dropped without a log line.

Fix 1 (`ebb6396`): a full sentence (three or more content words) with one new word is enough. A bare "Lasso" is still not added. A sentence that is not added is now logged. A4 then named lasso in 5 of 5 answers (`tests/a4_after_fix_gemini.json`).

Run on `ebb6396`: 40 of 41.
- A4 was right but said lasso twice: "... whereas lasso does. Lasso regression sets weights exactly to zero." The only "new" word was "sets", because the answer had "set" (three letters, too short to count as a content word).
- B5 ("Why does k-NN not need feature scaling?", a false premise) got "I don't know. The book does not cover this." The model itself set `in_book` to false, in one call; no code path was involved. B5 was right in the run before, and in 5 of 5 repeats after.
- C2 and C9 were each corrected once; both answers were right.

Fix 2 (`619a6f8`): words are compared by stem ("sets" = "set", "weights" = "weight") against every word of the answer. In 5 repeats of A4 lasso was named every time and never twice; B5 was right 5 of 5 (`tests/repeats_a4_b5_619a6f8_gemini.md`).

Run on `619a6f8`: the 25 questions answered were all right, including A4 (the follow-up call added "Lasso sets weights exactly to zero.") and B5. At C1 Gemini returned its quota error, and the API passed it on as a clear 503 ("the free quota for this model is used up for now (try again in about 10 hours)").

Files: `tests/results_full_eb633a1_gemini.md`, `tests/results_full_ebb6396_gemini.md`, `tests/results_full_619a6f8_gemini.md` and `tests/repeats_a4_b5_619a6f8_gemini.md`, with the judgments in their `_manual.json` files. Three new offline tests cover the two fixes: one fails on `eb633a1`, another on `ebb6396`.

## Codex audit of `ed89a46` (11 December 2026, about 3 AM)

Codex found one more problem: very small results were still shown as 0. The fix in `aae2e79` kept numbers down to 0.000000001, but anything smaller was rounded to 0 first. So the sigmoid at z = −25 (about 1.389e-11) was shown as 0, in the answer and in the working.

Fix (commit `75772f7`): only an exact zero is shown as 0, and results below 0.000001 use scientific notation. Rounding noise from subtracting two nearly equal numbers (`0.1 + 0.2 - 0.3` gives 0.0000000000000000555) is set to 0 where it happens (this rule went too far and was removed; see "Codex audit of `f30b8f2`"). Three new tests fail on the old code. All 138 worked calculations in the saved answers show the same numbers as before.

### Live checks with `75772f7`

| Model | Asked | Automatic check | Correct by hand | Notes |
|---|---|---|---|---|
| Groq `openai/gpt-oss-120b`, over HTTP | A1, A2, A3, A4, C9 | 5 of 5 | 5 of 5 | A2's answer is only "Reject": right, but it does not show the path through the tree. C9 was corrected once (the model wrote a name, `0.95*ill`). |
| Groq, over HTTP | C9 three more times | 2 of 3 | 2 of 3 | Both answers were corrected once (a name again). The third got Groq's quota message: the free daily quota ran out again after 7 questions. |
| Gemini, in Python | "What is the value of the sigmoid function at z = -25?" | - | right | 1.389e-11 in the answer and in the working; formula, p. 20 (`tests/tiny_result_live_gemini.json`). |

Files: `tests/results_submission_check_groq.md` and `tests/results_submission_c9_repeats_groq.md`, with the judgments in their `_manual.json` files.

C9 over all of 11 December: 10 answers (7 on Gemini, 3 on Groq), and every one needed a corrected reply. 9 had the right number, one of them with a garbled aside; 1 failed with a 503.

## Fourth audit (11 December 2026, early morning)

Claude Code audited commit `aae2e79`. No problem was found in the answers or in the earlier fixes. Checks that passed:
- a fresh clone from GitHub, with only the book added and no API keys, built the index and passed the offline tests;
- 164 answers on 16 threads at once (fake model) gave no errors, and every search result was the same as one at a time;
- for all 41 test questions, the reference answer's required words are on the page the question should cite;
- every value that a figure description reads off a plot is marked "about".

Fixed:
- four stale sentences in these documents;
- a question with a broken character (`\ud800`) gave HTTP 500; it now gets 400;
- two lines in `app/extract.py` that had lost their line breaks were reformatted (the extracted blocks are identical before and after).

Not changed: three compound words lose their hyphen (see README). Fixing that would change the index that the full 41-question run used.

## Third audit (11 December 2026, early morning)

Claude Code audited commit `1c72456` again. It found:
- a calculation that could keep the server busy for minutes (nested powers);
- intervals such as `[0, 1]` deleted from answers;
- very small results shown as 0;
- two problems in the token statistics;
- that the table check had only been tested on Table 3.5.1.

The fixes are listed under "Smaller problems" below.

Was the 41-question run repeated? No. These fixes do not change any answer in the saved runs:
- all 115 worked calculations in the saved answers give the same numbers with the new calculator;
- the new bracket rule removes text only where the old rule did, and also "[excerpts 1, 2]", which no saved answer contains;
- none of the 237 saved answers shows a removed interval.

### Live check on Gemini after the fixes

Asked straight to the Python code, not over HTTP (`tests/after_third_audit_gemini.md`, `tests/after_third_audit_c9_repeats_gemini.md`):

| Questions | Automatic check | Correct by hand | Notes |
|---|---|---|---|
| A3, C2, C8, C9, B3 | 4 of 5 | 4 of 5 | C9: no usable answer. The first reply had no `in_book` field, and the corrected one used a name (`ill * 0.95`), so the API returned a clear 503. C2 was corrected once. |
| C9 three more times | 3 of 3 | 2 of 3 | Each was corrected once (`round()`). All three give 27.94%, but one also has a garbled aside written by the model: "(9 100 * 0 or 9 800 * 0.05)". |

Docker with the fixed code: the rebuilt image answered the house-price question correctly ($179,500, with the working), returned 400 for an empty question, and `/stats` counted the answer.

C9 is the weakest question. On 11 December all 5 of its answers needed a corrected reply. 3 were fully right, 1 had the right number with a garbled aside, and 1 failed with a 503.

## Final run (11 December 2026, after the second audits)

Two more audits of commit `c7d11af` (one by Codex, one by Claude Code) found more problems; they and their fixes are listed under "Smaller problems" below. After the fixes, the whole suite was run again over HTTP.

### Gemini `gemini-3.5-flash-lite`, 41 questions

- 41 of 41 passed the automatic check.
- By hand, 41 of 41 were correct, with every source on the expected page. TODO (Alif): these judgments were made by Claude Code; check them yourself.
- C9's first reply used `round()`. The calculator refused it, the model was asked once more, and the corrected reply was right (190 / 680 = 27.94%).
- There were no service errors.
- The code was commit `1c72456`. The wording of the follow-up prompt was changed after the run had started. The follow-up did not run in any of the 37 answers that called the model, so that change could not affect these results.
- The answers are in `tests/results_final_gemini.md` and `.json`, and the manual judgments in `tests/results_final_gemini_manual.json`.

### Other live checks on the final code

- "Define split, impurity, entropy and Gini index." cited pages 33 and 34, and its answer uses both pages.
- Called directly, the follow-up added the right sentence in 5 of 5 live calls (`tests/follow_up_live_gemini.json`; see "No without the alternative" below).
- The rebuilt Docker image answered the house-price question correctly ($179,500, with the working), and returned 400 for an empty question.

Groq was not used for this full run. Its free daily token quota ran out on 10 December. A full run uses about 41 x 2,000 to 4,000 tokens, which would also use up the quota needed to record the demo.

## Results after the fixes (10 December 2026, evening)

The fixes come from an audit of commit `3c53904` (see `AI_USAGE.md`). These runs used the code of 10 December; the last two rows are commit `c7d11af`. The final run on the code after the second audits is above.

### Gemini `gemini-3.5-flash-lite`

| Run | Code | Asked | Automatic check | Correct by hand | Notes |
|---|---|---|---|---|---|
| Run 1 | before the last three fixes below | 41 | 37 | 39 answers, 2 of them on the wrong page | D3 and C9 wrong; T1 and P3 on the wrong page |
| Run 1 repeats (C2, C3, A4, T5 x5) | same | 20 | 19 | 19 | 1 Gemini service error (HTTP 503) |
| Run 2 | final, except the rule against `round()` | 41 | 40 | 40 | C9: no usable answer (Gemini 503, then `round()` refused twice) |
| Run 2 repeats (8 questions x3) | same | 24 | 21 | 22 | C9 failed 2 of 3; T1 once too short |
| Final calculations (A3, C1-C9) | final | 10 | 10 | 10 | |
| C9 repeats | final | 3 | 3 | 3 | |

Groq `openai/gpt-oss-120b` (the model used for the demo): the free daily token quota ran out on the evening of 10 December. Only A1 was answered with commit `c7d11af` (correct, Table A.1.1, p. 47); every later question got the API's quota message. To finish this run later, use `python scripts/evaluate.py --via-http http://127.0.0.1:8000 --out results_after_fixes_groq --resume`. Groq's results before the fixes are below.

### The four task examples (run 2, Gemini)

| Question | Answer | Source |
|---|---|---|
| Which algorithms are slow to scale to big data? | k-NN and kernel SVM | Table A.1.1, p. 47 |
| Loan tree: income above 40k, debt ratio 0.5. Approve? | No, Reject | Figure 7.1.1, p. 33 |
| House-price model: 70 m², 5 years old. Price? | 179.5 thousand dollars ($179,500), with the working `40 + 2.1 × 70 − 1.5 × 5` | p. 16 |
| Does ridge regression set weights to exactly zero? | No; lasso sets weights exactly to zero (all 10 attempts after the fixes named lasso) | Table 3.5.1, p. 18 |

### Speed

- Gemini usually answered in 2 to 3 seconds.
- Some answers took 10 to 50 seconds, because Gemini returned "service unavailable" and the call was retried.

### Run 2, per question

| ID | Try | Type | Question | Answer (shortened) | Sources | Auto: answer | Auto: source | Manual |
|---|---|---|---|---|---|---|---|---|
| A1 | 1 | table | Which algorithms are slow to scale to big data? | According to Table A.1.1, the algorithms that are slow to scale to big data are k-nearest neighbours and kernel SVM. | Table A.1.1 p47 | yes | yes | yes |
| A2 | 1 | figure | Loan tree: income above 40k, debt ratio 0.5. Approve? | No - following the loan approval tree (Figure 7.1.1), for an income above 40k and a debt ratio of 0.5 (which is above 0.45), the final prediction is 'Reject'. | Figure 7.1.1 p33 | yes | yes | yes |
| A3 | 1 | calculation | House-price model: 70 m², 5 years old. Price? | Using the house-price model with an intercept of 40, a weight of 2.1 on area in square metres, and a weight of -1.5 on age in years, the predicted price for a 70 m2 house aged 5 years is 179.5 thousand dollars ($179,5... | text p16 | yes | yes | yes |
| A4 | 1 | table | Does ridge regression set weights to exactly zero? | No, ridge regression does not set weights to exactly zero. Lasso sets weights exactly to zero. | Table 3.5.1 p18 | yes | yes | yes |
| T1 | 1 | text | What is overfitting? | A model overfits when it learns the noise and accidental quirks of its particular training sample along with the real pattern, performing very well on the training data but noticeably worse on new data. | text p16 | yes | yes | yes |
| T2 | 1 | text | What does dropout do while a network is training? | Dropout randomly switches off a fraction of the units during each training step to force the network not to rely on any single unit. | text p41 | yes | yes | yes |
| T3 | 1 | text | What is the validation set used for, and why does it become less reliable over time? | The validation set is used to compare candidate models and choose hyperparameters. It gradually becomes less reliable as an estimate of true performance because decisions are made by looking at it. | text p24 | yes | yes | yes |
| T4 | 1 | text | What does the elbow method plot? | The elbow method plots the within-cluster sum of squares against the number of clusters. | text p44 | yes | yes | yes |
| T5 | 1 | text | Since ridge regression sets many weights to exactly zero, is it a good choice for feature selection? | No - the book says the opposite: ridge regression rarely sets any weight exactly to zero, whereas lasso sets weights exactly to zero and performs automatic feature selection. | Table 3.5.1 p18; text p17 | yes | yes | yes |
| P1 | 1 | text | What is information gain? | Information gain is the reduction in impurity achieved by a split: the impurity of the parent group minus the size-weighted average impurity of the child groups. | text p34 | yes | yes | yes |
| P2 | 1 | text | Define Laplace (add-one) smoothing. | Laplace (add-one) smoothing adds a small imaginary count to every feature value in every class before probabilities are calculated. It prevents a value never seen with a class in training from receiving a probability ... | text p31 | yes | yes | yes |
| P3 | 1 | text | What are Gaussian, Bernoulli and multinomial Naive Bayes? | Gaussian, Bernoulli, and multinomial Naïve Bayes are variants that differ in how they model each feature within a class: Gaussian Naïve Bayes assumes continuous features follow a bell curve, Bernoulli Naïve Bayes mode... | text p31 | yes | yes | yes |
| B1 | 1 | table | Which algorithms in the book do not scale well to big data? | According to Table A.1.1, the algorithms that are slow to scale to big data are k-nearest neighbours and kernel SVM. | Table A.1.1 p47 | yes | yes | yes |
| B2 | 1 | table | Which kernel has a width (gamma) setting to tune? | The Radial basis function kernel has a width (gamma) setting to tune, according to Table 7.3.1. | Table 7.3.1 p36 | yes | yes | yes |
| B3 | 1 | table | What is the output range of the tanh activation function? | The output range of the tanh activation function is −1 to 1. | Table 8.2.1 p40 | yes | yes | yes |
| B4 | 1 | table | In the toy housing dataset, how old is house 3 and what is its price? | In the toy housing dataset (Table 1.2.1), house 3 is 32 years old and has a price of 190 thousand dollars ($190,000). | Table 1.2.1 p6 | yes | yes | yes |
| B5 | 1 | table | Why does k-NN not need feature scaling? | No - the book says the opposite: k-NN does need feature scaling, whereas Naïve Bayes does not. | Table 6.2.1 p31; Table A.1.1 p47 | yes | yes | yes |
| F1 | 1 | figure | My income is above 40k and my debt ratio is 0.5. What does the loan decision tree decide? | According to Figure 7.1.1, starting with the root question 'Income above 40k?' (yes) and then checking 'Debt ratio above 0.45?' with a debt ratio of 0.5 (which is above 0.45), the decision tree reaches the leaf 'Rejec... | Figure 7.1.1 p33 | yes | yes | yes |
| F2 | 1 | figure | In the ROC curve figure, which classifier has the higher AUC, and what are the two values? | According to Figure 5.3.1, k-NN (k=15) has the higher AUC with a value of 0.95, while logistic regression has an AUC of 0.86. | Figure 5.3.1 p27 | yes | yes | yes |
| F3 | 1 | figure | In the bias-variance figure, what happens to bias and variance as model complexity grows? | As model complexity grows, bias falls and variance rises. | Figure 3.4.1 p18 | yes | yes | yes |
| F4 | 1 | figure | In the decision tree figure, what happens to an applicant whose income is not above 40k and who has no guarantor? | According to Figure 7.1.1, an applicant whose income is not above 40k and who has no guarantor receives the final prediction "Reject". | Figure 7.1.1 p33 | yes | yes | yes |
| F5 | 1 | figure | In the five-fold cross-validation diagram, how is the final cross-validation score obtained? | In the five-fold cross-validation diagram (Figure 5.2.1), the cross-validation score is obtained as the average of the five scores. | Figure 5.2.1 p25 | yes | yes | yes |
| D1 | 1 | figure | In the loan decision tree (Figure 7.1.1), what happens to an applicant whose income is exactly 40k and who has a guarantor? | In Figure 7.1.1, the root question asks 'Income above 40k?'. An income of exactly 40k is not above 40k (the answer is 'no'), leading to the next question 'Has guarantor?'. Since the applicant has a guarantor, the path... | Figure 7.1.1 p33 | yes | yes | yes |
| D2 | 1 | figure | In the loan decision tree (Figure 7.1.1), what happens to an applicant whose income is exactly 40k and who has no guarantor? | According to Figure 7.1.1, an applicant whose income is not above 40k (which includes an income of exactly 40k) and who has no guarantor is rejected. | Figure 7.1.1 p33 | yes | yes | yes |
| D3 | 1 | figure | In the loan decision tree (Figure 7.1.1), an applicant earns 60k and has a debt ratio of exactly 0.45. What is the decision? | According to Figure 7.1.1, for an income of 60k (which is above 40k) and a debt ratio of exactly 0.45 (which is not above 0.45), the decision is to approve. | Figure 7.1.1 p33 | yes | yes | yes |
| C1 | 1 | calculation | Using the house price model from the book, what is the predicted price of a 70 square metre house that is 5 years old? | Using the house-price model with an intercept of 40, an area weight of 2.1, and an age weight of -1.5, the predicted price for a 70 m2 house aged 5 years is 179.5 thousand dollars ($179,500).  Working (calculated in P... | text p16; text p19 | yes | yes | yes |
| C2 | 1 | calculation | The fraud model's threshold is lowered and it now flags 300 transactions, 95 of them fraudulent. What are its precision and recall? | Using the total number of 100 fraudulent transactions from the fraud model example, the new precision is 0.3167 and the new recall is 0.95.  Working (calculated in Python): precision: 95 / 300 = 0.3167; recall: 95 / 1... | text p28; text p26 | yes | yes | yes |
| C3 | 1 | calculation | What is the value of the sigmoid function at z = 2? | The value of the sigmoid function at z = 2 is 0.8808.  Working (calculated in Python): sigmoid val: 1 / (1 + exp(-2)) = 0.8808. | formula p20 | yes | yes | yes |
| C4 | 1 | calculation | In the book's house price example, the 100 square metre house aged 20 years actually sold for 235. What is the residual? | Using the house-price model where the true price is 235 and the predicted price is 220, the residual is +15.  Working (calculated in Python): predicted price: 40 + 2.1 × 100 − 1.5 × 20 = 220 thousand dollars; residual... | text p16 | yes | yes | yes |
| C5 | 1 | calculation | In the medical test example, what percentage of the positive results are true cases? | In the medical-test example, about 16% of the positive results are true cases. | text p11 | yes | yes | yes |
| C6 | 1 | calculation | Using the house price model from the book, what is the predicted price of a 120 square metre house that is 10 years old? | Using the house-price model from the book with an intercept of 40, a weight of 2.1 on area in square metres, and a weight of -1.5 on age in years, the predicted price for a 120 m2 house aged 10 years is 277 thousand d... | text p16 | yes | yes | yes |
| C7 | 1 | calculation | The fraud model's threshold is changed so that it flags 200 transactions, 90 of them fraudulent. What are its precision and recall? | Using the fraud model example with 100 total fraudulent transactions, the precision is 0.45 and the recall is 0.9.  Working (calculated in Python): precision: 90 / 200 = 0.45; recall: 90 / 100 = 0.9. | text p28; text p26; Table 5.3.2 p26 | yes | yes | yes |
| C8 | 1 | calculation | What is the value of the sigmoid function at z = -1? | The sigmoid function converts any real number using sigmoid(z) = (1) / (1 + e^(−z)). Its value at z = -1 is approximately 0.2689.  Working (calculated in Python): sigmoid neg1: 1 / (1 + exp(-(-1))) = 0.2689. | formula p20 | yes | yes | yes |
| C9 | 1 | calculation | In the medical test example, if the disease affected 2% of the population instead of 1%, what share of the positive results would be true cases? | HTTP 503: {"detail":"The language model's answer could not be checked (the calculation 'share_rounded' = round(100 * (10000 * 0.02 * 0.95) / (10000 * 0.02 * 0.95 + (10000 - 10000 * 0.02) * 0.05)) could not be done: no... | - | NO | NO | NO (no usable answer: Gemini 503 at first, then the model used round() twice and the API refused (controlled 503)) |
| N1 | 1 | not_in_book | What is the capital of France? | I don't know. The book does not cover this. | - | yes | yes | yes |
| N2 | 1 | not_in_book | How do I fine-tune a large language model with LoRA? | I don't know. The book does not cover this. | - | yes | yes | yes |
| N3 | 1 | not_in_book | How does the PPO algorithm work in reinforcement learning? | I don't know. The book does not cover this. | - | yes | yes | yes |
| N4 | 1 | not_in_book | How does XGBoost handle missing values? | I don't know. The book does not cover this. | - | yes | yes | yes |
| N5 | 1 | not_in_book | Who won the 2022 FIFA World Cup? | I don't know. The book does not cover this. | - | yes | yes | yes |
| N6 | 1 | not_in_book | What random seed was used to generate the noisy samples in Figure 3.3.1? | I don't know. The book does not cover this. | - | yes | yes | yes |
| N7 | 1 | not_in_book | How many trees does scikit-learn's RandomForestClassifier use by default? | I don't know. The book does not cover this. | - | yes | yes | yes |

Files:
- `tests/results_after_fixes_gemini_run1.*` and `tests/results_after_fixes_gemini.*` are runs 1 and 2;
- `tests/repeats_after_fixes_gemini_run1.*` and `tests/repeats_after_fixes_gemini.*` are their repeats;
- `tests/final_calcs_gemini.*` and `tests/final_c9_repeats_gemini.*` are the final calculation runs.

## Before the fixes (10 December 2026, afternoon)

The first 25 questions, run on commit `3c53904`:

| Model | Answer correct (by hand) | Miss |
|---|---|---|
| Groq `openai/gpt-oss-120b` | 24 of 25 | C2: said recall cannot be calculated |
| Gemini `gemini-3.5-flash-lite` | 24 of 25 | C3: said "I don't know" for the sigmoid at z = 2 |

Their answers are in `tests/results_groq.*` and `tests/results_gemini.*`. These runs scored the page and the label separately, so a pair from two different sources could pass. The checker now requires both on one source.

## Three mistakes and why they happened

### 1. Right answer, wrong page

#### What happened, three times

1. In the first full run, the definitions of dropout and the elbow method were cited one page too early (40 instead of 41, 43 instead of 44).
2. After that fix, the audit found that "What is information gain?" was still cited on page 33, although the definition is printed on page 34.
3. In run 1 after the second fix, "What is overfitting?" was cited on page 17 instead of 16, and the Naive Bayes variants on page 30 instead of 31.

#### Why

1. Chunks were packed across page breaks, and a chunk reports the page where it starts.
2. The first fix stopped packing across pages. But a definition box that itself runs over a page break was still one chunk, cited by its first page. Eight chunks are like this.
3. After the second fix, the model was asked which page it used, and it often named the wrong one.

#### Fix

- Each chunk now records where every page's text starts.
- The cited page is the one whose text shares clearly the most words with the answer. The model's choice only breaks a close call.
- The second audits found that this rule dropped a second page when an answer used facts from both pages. Now a second page that the model also names is kept when a sentence uses words printed only on that page.
- In run 2 and all repeats, T1, P1, P2 and P3 cite the right page. Seven offline tests check this.

### 2. "I don't know" for questions the book can answer

#### What happened

- Before the fixes, "What is the sigmoid at z = 2?", the fraud exercise and a false-premise question got "I don't know".
- In the fix round, "If the disease affected 2% of the population instead of 1% ..." (C9) got "I don't know".

#### Why

- The first prompt said to answer "I don't know" if the excerpts do not answer the question. The book gives the sigmoid formula, not its value at 2.
- The fix round added a rule to refuse details the book never states. The model then also refused this what-if question, whose answer the book does not print either.

#### Fix

The prompt defines `in_book` exactly:
- it is true when the excerpts contain the facts, a formula or worked example to calculate with, or a fact that contradicts the question;
- a what-if question that changes numbers in a book example is calculated, not refused;
- it is false when the topic is missing, or when a specific fact is neither stated nor calculable.

The two detail questions (N6, N7) are still refused, and C9 was correct in all 4 attempts with the final code.

### 3. "Recall cannot be calculated" (the fraud exercise)

#### What happened

For "The fraud model's threshold is lowered and it now flags 300 transactions, 95 of them fraudulent. What are its precision and recall?", the answer gave the precision (95 / 300). It then said recall could not be calculated. Groq did this in its last run before the fixes, and was right in 3 repeats straight after.

#### Why

The exercise only says "the fraud model". The number of actual frauds (100) is in the worked example on page 26. Retrieval found the example, but the model did not connect the two.

#### Fix

The prompt tells the model to find every number a formula needs in the named example before writing the expression, and to say which numbers it took. Since the fixes, every Gemini answer to C2 used the 100 frauds: runs 1 and 2, 7 repeats and the final run (one more attempt got a Gemini service error instead of an answer). The same rule handled a new version with other numbers (C7: 90 / 200 and 90 / 100).

### Smaller problems found and fixed

- Boundary of the loan tree. In run 1, "debt ratio of exactly 0.45" was treated as above 0.45, so the answer was Reject. The prompt now says "above 0.45" means strictly greater. Since then, D3 was right in 4 of 4 attempts.
- "No" without the alternative. "Does ridge regression set weights to exactly zero?" was sometimes answered only "No". A "No" answer that cites a table but names nothing that does have the property now gets one short follow-up question to the model. The reply is added only if the excerpts support it (see "Groq check of A4, B5 and C9" for the case of an excerpt the answer did not cite).
  - In 146 live answers after the first fixes (Gemini and Groq), the follow-up ran once, and in the 37 answers of the final run that called the model it never ran. Gemini's lasso answers came from the model filling `true_instead` itself.
  - The one time it ran, in the second audit (Groq, 10 December, late night), Groq left the field empty and the follow-up call hit Groq's free quota. The answer was "No, ridge regression does not set weights exactly to zero ..." without lasso. So on Groq this example depends on having quota for the extra call.
  - When the follow-up was called directly on Gemini on 11 December, the first wording got only "Lasso". A bare name is too short to be added, so the answer still had no alternative. The prompt now asks for one full sentence that names the method and states the property. Then 5 of 5 calls worked: "Lasso sets weights exactly to zero." three times, and the right sentences for two other "No" questions on Table 3.5.1 (`tests/follow_up_live_gemini.json`, made with `scripts/check_follow_up.py`).
- A wrong table sentence passed the support check. Found in the second audits: "Ordinary least squares sets weights exactly to zero." has all its words in Table 3.5.1, so the word check accepted it, but the table says "no" for that cell. The check now looks up the cells whose row and column a sentence names, and drops the sentence when they contradict it. None of the 52 sentences about tables in the saved answers is flagged as contradicting its table, and all 11 test sentences on Table 3.5.1 are judged right.
  - It is not reliable on other tables. The third audit tried 24 sentences on seven tables. 17 were judged right. 6 false sentences were accepted, for example "Linear regression is slow to scale to big data" (a "yes" cell is only checked for "not"). 1 true sentence was dropped. These 7 are kept as `xfail` tests, and the README lists the reasons. It is a check on words and cells, not proof.
- Braces that were not a valid placeholder (`{price-usd}`) were shown in the answer as they were. They now make the reply unusable, so it is corrected once or refused. Set notation such as `{0, 1}` is left alone.
- A cache with the wrong vector width was accepted, and the next search then failed. The cache is now rebuilt when the vector shape differs from the recorded one or from what the embedding model produces, or when a value is not a number.
- `25%` was not understood by the calculator. It is now 0.25.
- Token counts in `/stats` missed the corrected reply and the follow-up call. They now add up over every model call for a question.
- A very large whole-number result gave HTTP 500. Found in the second audit: a calculation such as `99999**99` raised an error outside the calculator's checks. It is now a calculation error, which goes through the same correction and 503 path; two tests cover it.
- Nested powers could keep the server busy for minutes. Found in the third audit. The fix above covered one case only: `(((10**100)**100)**100)**100` was still worked out as a whole number with 100 million digits, and one more level would need about 4 GB of memory. The calculator then worked in floats, so such a number failed at once with "too large". It now works in decimal (see "Codex audit of `f30b8f2`") and keeps the same limits: numbers within a float's range and exponents up to 100.
- Intervals were deleted from answers. The rule that removes excerpt numbers like `[4]` also removed `[0, 1]`, so "outputs values in [0, 1]" became "outputs values in". Brackets are now removed only when every number in them is a real excerpt number. No saved answer had been hit.
- Very small results were shown as 0 (`0.00001` became "0"). Numbers below 0.01 now keep four significant digits.
- Two problems in the token statistics. The tokens of a reply that was not JSON were not counted, and `/stats` gave a bare HTTP 500 when the last line of its log was cut off (for example when the server stopped while writing it). Both are fixed and tested.
- A calculation that used an earlier one's name. On Groq (11 Dec, web page), A3 got a 503: the model wrote `pred_usd = pred * 1000`, and the calculator refused the name `pred` in the first reply and in the corrected one. Now the name of an earlier calculation is replaced by that calculation's expression in brackets, so the working shows `(40 + 2.1 × 70 − 1.5 × 5) × 1000 = 179,500`. Any other name is still refused. Two tests; the 199 saved calculations give the same results.
- Calculations the calculator refuses. The model sometimes wrote `round(...)` or a variable name (`ill * 0.95`). No number was invented: the model was asked once more, and on a second failure the API returned a clear 503. The prompt now says results are rounded automatically, and the error message names what is allowed.
- Restated number, mixed table cell, a spurious "No", odd characters (non-breaking hyphens) and Gemini's 20-requests-a-day model were fixed in the first round (see the git history).

## Limits of this test

- The questions were written by us (Claude Code drafted them; the four task examples are from the task). Questions from someone else may be harder.
- The full 41-question runs were on Gemini flash-lite only: `1c72456`, `eb633a1` and `ebb6396` in full, and `619a6f8` up to question 25, when Gemini's free daily quota ran out. The current code (`19a3e24`) differs from `619a6f8` in the calculator, which was checked offline, and in the support check for an added sentence. Live, only Groq's answers to A1-A3, A4 and B5 used `ed1a239`, and only A4 (right) used `19a3e24`. C9 has not been answered on either. Groq, the demo model, ran out of free quota on 10 December. With commit `75772f7` it answered the four task examples and C9 three times before its quota ran out again. Groq was then kept for the demo, except for two checks of `ed1a239`: A1-A3 right, then a quota error at A4; later B5 right, A4 without lasso and a quota error at C9. With `19a3e24`, A4 was right and C9 got a quota error again.
- Answers vary between runs even at temperature 0. That is why the repeats are reported with every attempt.
- The manual review was done by an AI assistant, not by a second person.
- Between `1c72456` and `eb633a1` no full run was made, only small live runs (the reasons are under "Third audit" above). The full re-runs then found the A4 bug described under "Full re-runs".
