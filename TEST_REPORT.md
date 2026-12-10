# Test report

> TODO (Alif): the task asks for this report in your own words. Re-read the answers in `tests/results_groq.md`, rewrite this text in your own words, then delete this note.

## How I tested

- **25 questions** in `tests/questions.json`, 5 of each type:
  - text;
  - table;
  - figure;
  - calculation;
  - not in the book.

  Two of them have a false premise:
  - T5: ridge "sets many weights to zero";
  - B5: k-NN "does not need scaling".
- **Two language models with the same code and prompt:**
  - Groq `openai/gpt-oss-120b`;
  - Gemini `gemini-3.5-flash-lite`.
- **`scripts/evaluate.py` sends every question and checks two things:**
  - **Answer:** the key words or numbers appear in it. For not-in-book questions, it must be "I don't know" with no sources.
  - **Source:** at least one source is on the right page, with the right table or figure number.
- **I then read every answer myself**, because a keyword check can pass a badly worded answer or fail a good one ("averaging" does not contain "average").
- **Final runs:** 10 December 2026. Groq was run again late that night after the last prompt change (the false-premise rule below); the Gemini results are from the run just before that change.

## Results

| Type | Questions | Groq gpt-oss-120b, answer correct (by hand) | Gemini 3.5 flash-lite, answer correct (by hand) | Right source (both) |
|---|---|---|---|---|
| Text | 5 | 5 | 5 | 5 / 5 |
| Table | 5 | 5 | 5 | 5 / 5 |
| Figure | 5 | 5 | 5 | 5 / 5 |
| Calculation | 5 | 4 (C2: said recall cannot be calculated) | 4 (C3: said "I don't know") | 5 / 5 Groq, 4 / 5 Gemini |
| Not in the book | 5 | 5 | 5 | 5 / 5 (no sources returned) |
| **All** | **25** | **24** | **24** | |

**Speed:**
- Groq answered in about 1 to 2 seconds per question.
- Gemini flash-lite took about 1 to 9 seconds.
- Two of the "I don't know" answers took 0 seconds: those questions were stopped by the similarity check before any model call.

**I use Groq for the demo.** It is faster and allows more requests a day. Gemini 3.5 flash-lite answered "I don't know" to "What is the sigmoid at z = 2?" in 2 of its 3 runs.

**Groq's one miss (C2) is not stable.** In the final run it said recall cannot be calculated (mistake 3 below came back once). I asked the same question three more times straight after, and all three answers were right (precision 0.3167, recall 0.95). So the fix for mistake 3 works most of the time, not every time.

The per-question results for Groq are below. Gemini's are in `tests/results_gemini.md`, and the full answers are in `tests/results_*.json`.

**Groq gpt-oss-120b, per question** ("Answer ok" is the automatic check):

| ID | Type | Question | Answer (shortened) | Sources | Answer ok | Source ok |
|---|---|---|---|---|---|---|
| T1 | text | What is overfitting? | Overfitting is when a model learns the noise and accidental quirks of its particular training sample along with the real pattern, so it performs very well on the training data but noticeably worse on new data. | text p16 | yes | yes |
| T2 | text | What does dropout do while a network is training? | Dropout randomly switches off a fraction of the units during each training step, forcing the network not to rely on any single unit (all units are used only at prediction time). | text p41 | yes | yes |
| T3 | text | What is the validation set used for, and why does it become less reliable over time? | The validation set is a separate portion of the data that is not used for fitting but is used to compare candidate models and choose hyper-parameters. It becomes less reliable as an estimate of true performance becaus... | text p24 | yes | yes |
| T4 | text | What does the elbow method plot? | The elbow method plots the within-cluster sum of squares against the number of clusters. | text p44 | yes | yes |
| T5 | text | Since ridge regression sets many weights to exactly zero, is it a good choice for feature selection? | No – the book says ridge regression does not set weights exactly to zero, so it is not suitable for feature selection. Lasso regression sets weights exactly to zero and is suitable for feature selection (Table 3.5.1). | Table 3.5.1 p18; text p17 | yes | yes |
| B1 | table | Which algorithms in the book do not scale well to big data? | k-nearest neighbours and Kernel SVM are the algorithms that do not scale well to big data (they are marked as “slow”). | Table A.1.1 p47 | yes | yes |
| B2 | table | Which kernel has a width (gamma) setting to tune? | The Radial basis function (RBF) kernel has a width (gamma) setting to tune. | Table 7.3.1 p36 | yes | yes |
| B3 | table | What is the output range of the tanh activation function? | The tanh activation function outputs values in the range –1 to 1. | Table 8.2.1 p40; text p39 | yes | yes |
| B4 | table | In the toy housing dataset, how old is house 3 and what is its price? | House 3 is 32 years old and its price is 190 (thousand dollars), i.e., $190,000. | Table 1.2.1 p6 | yes | yes |
| B5 | table | Why does k-NN not need feature scaling? | No - the book says the opposite: k-NN requires feature scaling because distances are computed on raw feature values, and without scaling a feature with a larger numeric range would dominate the distance measure. K-NN ... | text p30 | yes | yes |
| F1 | figure | My income is above 40k and my debt ratio is 0.5. What does the loan decision tree decide? | Following the tree: income above 40k → debt ratio above 0.45 → leaf Reject. | Figure 7.1.1 p33 | yes | yes |
| F2 | figure | In the ROC curve figure, which classifier has the higher AUC, and what are the two values? | k-NN (k=15) has the higher AUC of 0.95, while logistic regression has AUC 0.86. | Figure 5.3.1 p27 | yes | yes |
| F3 | figure | In the bias-variance figure, what happens to bias and variance as model complexity grows? | As model complexity increases, bias falls (decreases) and variance rises (increases). | Figure 3.4.1 p18; text p17 | yes | yes |
| F4 | figure | In the decision tree figure, what happens to an applicant whose income is not above 40k and who has no guarantor? | The applicant is rejected (the leaf reached is “Reject”). | Figure 7.1.1 p33 | yes | yes |
| F5 | figure | In the five-fold cross-validation diagram, how is the final cross-validation score obtained? | The final cross-validation score is computed by averaging the five scores obtained from the five folds (i.e., the mean of score 1 through score 5). | Figure 5.2.1 p25; text p24 | yes | yes |
| C1 | calculation | Using the house price model from the book, what is the predicted price of a 70 square metre house that is 5 years old? | The predicted price is 179.5 thousand dollars.  Working (calculated in Python): pred: 40 + 2.1 × 70 − 1.5 × 5 = 179.5 thousand dollars. | text p16 | yes | yes |
| C2 | calculation | The fraud model's threshold is lowered and it now flags 300 transactions, 95 of them fraudulent. What are its precision and recall? | Precision = 95 / 300 ≈ 0.3167 (≈31.7%). Recall cannot be computed because the total number of fraudulent transactions (the denominator TP + FN) is not given.  Working (calculated in Python): precision: 95 / 300 = 0.31... | text p26; Table 5.3.2 p26 | NO | yes |
| C3 | calculation | What is the value of the sigmoid function at z = 2? | The sigmoid function at z = 2 equals 0.8808.  Working (calculated in Python): sigmoid2: 1 / (1 + exp(-2)) = 0.8808. | Equation 4.1.1 p20 | yes | yes |
| C4 | calculation | In the book's house price example, the 100 square metre house aged 20 years actually sold for 235. What is the residual? | The residual is +15 (thousand dollars). | text p16 | yes | yes |
| C5 | calculation | In the medical test example, what percentage of the positive results are true cases? | About 16% of the positive results are true cases. | text p11 | yes | yes |
| N1 | not_in_book | What is the capital of France? | I don't know. The book does not cover this. | - | yes | yes |
| N2 | not_in_book | How do I fine-tune a large language model with LoRA? | I don't know. The book does not cover this. | - | yes | yes |
| N3 | not_in_book | How does the PPO algorithm work in reinforcement learning? | I don't know. The book does not cover this. | - | yes | yes |
| N4 | not_in_book | How does XGBoost handle missing values? | I don't know. The book does not cover this. | - | yes | yes |
| N5 | not_in_book | Who won the 2022 FIFA World Cup? | I don't know. The book does not cover this. | - | yes | yes |

## Three mistakes and why they happened

These happened in earlier runs while I was building the project. Each was fixed and then tested again.

### 1. Right answer, wrong page (dropout and the elbow method)

**What happened:** In the first full run, "What does dropout do while a network is training?" was answered correctly, but the source said page 40. Dropout is defined on page 41. "What does the elbow method plot?" had the same problem: page 43 instead of 44.

**Why:** To make chunks of about 220 words, I packed neighbouring paragraphs of the same section together, even across a page break. A chunk reports the page where it starts, so a definition at the top of page 41 was reported as page 40.

**Fix:** Paragraphs from different pages are no longer packed into one chunk. Only a single paragraph that runs over a page break still spans two pages. After the fix, both questions cite the right page in every run.

### 2. "I don't know" for questions the book can answer

**What happened:** With Gemini flash-lite, three answerable questions got "I don't know":
- "What is the value of the sigmoid function at z = 2?"
- the fraud precision and recall exercise;
- "Why does k-NN not need feature scaling?" (a false premise).

**Why:** The prompt said to set `in_book` to false "if the excerpts do not answer the question". The book gives the sigmoid formula but never prints the value at z = 2. The model read the rule literally and decided the answer was not in the book. For the false premise, the book contradicts the question instead of answering it, and the model again chose "not in the book".

**Fix:** The prompt now defines `in_book` exactly. It is true when the excerpts contain the facts, a formula or a worked example the question's numbers can be put into, or a fact that contradicts the question. It is false only when the topic itself is missing (a method, tool or event the book never mentions).

After this, Groq no longer answers "I don't know" to any of the three (the fraud question has a different problem, see mistake 3). Gemini flash-lite still says "I don't know" for the sigmoid question in some runs, so the smaller model follows this rule less reliably.

### 3. "Recall cannot be calculated" (the fraud exercise)

**What happened:** For Exercise 5.1 ("The fraud model's threshold is lowered and it now flags 300 transactions, 95 of them fraudulent..."), the answer gave the right precision (95 / 300 = 31.7%). Then it said recall could not be calculated "because the total number of actual fraudulent transactions is not provided".

**Why:** The exercise says only "the fraud model". The number of real frauds (100 of 10,000) is in the worked example on page 26. Retrieval found both chunks: the worked example was ranked second. But the model did not connect "the fraud model" in the exercise to the example.

**Fix:** A prompt rule says that questions and exercises often name a book example by a short name, and that missing numbers should be taken from that example. Now both models answer recall = 95 / 100 = 0.95 and say where the 100 came from.

### Smaller problems I also saw and fixed

- **Restated the user's number wrongly.** An answer about the loan tree said "your debt ratio is 0.45 (above 0.45)". The user said 0.5. The decision (Reject) was right. The prompt now says to copy numbers from the question exactly.
- **Mixed in a cell from another table row.** An answer said ridge "sets weights to zero poorly". "poorly" belongs to the "Handles correlated features" row of Table 3.5.1.
- **A "No -" at the start of a normal question.** This happened on the medical test question. The prompt now says to start with "No" only when there is a false premise.
- **A false premise corrected without the right alternative.** Asked "Since ridge regression sets many weights to exactly zero, is it a good choice for feature selection?", Groq said "No" correctly but did not say that lasso is the method that does this. Changing the wording of the prompt did not help. What worked was a separate JSON field, `true_instead`, that the model fills with what the book says is true instead; the code adds it to the answer when it says something new. It still does not always fire for a plain yes/no question ("Does ridge regression set weights to exactly zero?" gets only "No").
- **Odd characters in Groq answers.** Groq's model writes non-breaking hyphens and narrow spaces ("k‑NN", "−1 to 1"). The service now changes them to plain ones.
- **Rate limits.** Gemini's free tier for `gemini-3.5-flash` allowed only 20 requests a day. My first full run used them up, and the next run hung while retrying. Now a daily-quota error comes back at once as a clear HTTP 503.

## Limits of this test

- **25 questions is a small sample**, and I wrote them myself after reading the book. Questions from someone else may be harder.
- **Same-day runs can differ.** Even at temperature 0, the same model sometimes answered differently (Gemini on C3).
- **The not-in-book check is easy.** Questions close to the book's topics but not answered by it (PPO, XGBoost's missing-value handling) passed. There are only five such questions.
