| Category | Questions | Auto: answer | Auto: source | Manual: answer correct |
|---|---|---|---|---|
| table | 2 | 1 | 1 | 1 |
| figure | 1 | 1 | 1 | 1 |
| calculation | 1 | 1 | 1 | 1 |
| **all** | 4 | 3 | 3 | 3 |

| ID | Try | Type | Question | Answer (shortened) | Sources | Auto: answer | Auto: source | Manual |
|---|---|---|---|---|---|---|---|---|
| A1 | 1 | table | Which algorithms are slow to scale to big data? | k-nearest neighbours and Kernel SVM are slow to scale to big data. | Table A.1.1 p47 | yes | yes | yes (k-NN and kernel SVM, Table A.1.1 p. 47) |
| A2 | 1 | figure | Loan tree: income above 40k, debt ratio 0.5. Approve? | No, the loan would be rejected. | Figure 7.1.1 p33 | yes | yes | yes ('No, the loan would be rejected.' is right (Figure 7.1.1 p. 33) but does not show the path through the tree) |
| A3 | 1 | calculation | House-price model: 70 m², 5 years old. Price? | The predicted price is 179.5 thousand dollars ($179500).  Working (calculated in Python): price k: 40 + 2.1 × 70 − 1.5 × 5 = 179.5; price usd: (40 + 2.1 × 70 − 1.5 × 5) × 1000 = 179,500. | text p16 | yes | yes | yes (179.5 thousand dollars with the working, p. 16; the first reply was corrected once (it used a name, price*1000); the model typed '$179500' without a comma in the answer, the working shows 179,500) |
| A4 | 1 | table | Does ridge regression set weights to exactly zero? | HTTP 503: {"detail":"Groq: the free quota for this model is used up for now (try again in about 6 minutes). Set another model in .env (e.g. GEMINI_MODEL) or use another provider."} | - | NO | NO | NO (not answered: Groq's free daily token quota ran out (HTTP 503 with a clear message, 'try again in about 6 minutes'); the run stopped here, so B5 and C9 were not asked) |
