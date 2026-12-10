| Category | Questions | Auto: answer | Auto: source | Manual: answer correct |
|---|---|---|---|---|
| table | 2 | 2 | 2 | 2 |
| figure | 1 | 1 | 1 | 1 |
| calculation | 2 | 2 | 2 | 2 |
| **all** | 5 | 5 | 5 | 5 |

| ID | Try | Type | Question | Answer (shortened) | Sources | Auto: answer | Auto: source | Manual |
|---|---|---|---|---|---|---|---|---|
| A1 | 1 | table | Which algorithms are slow to scale to big data? | k-nearest neighbours and Kernel SVM are slow to scale to big data. | Table A.1.1 p47 | yes | yes | yes (k-NN and kernel SVM, Table A.1.1 p. 47) |
| A2 | 1 | figure | Loan tree: income above 40k, debt ratio 0.5. Approve? | Reject | Figure 7.1.1 p33 | yes | yes | yes ('Reject' is right (Figure 7.1.1 p. 33), but the answer is only that word: it does not show the path through the tree that the prompt asks for) |
| A3 | 1 | calculation | House-price model: 70 m², 5 years old. Price? | The model predicts a price of 179.5 thousand dollars ($179,500).  Working (calculated in Python): price: 40 + 2.1 × 70 − 1.5 × 5 = 179.5; price usd: (40 + 2.1 × 70 − 1.5 × 5) × 1000 = 179,500. | text p16 | yes | yes | yes (179.5 thousand dollars ($179,500) with the working, p. 16) |
| A4 | 1 | table | Does ridge regression set weights to exactly zero? | No, ridge regression does not set weights exactly to zero (Table 3.5.1 shows “no” for ridge, and the text says it “rarely sets any weight exactly to zero”). Lasso regression drives many weights to exactly zero. | Table 3.5.1 p18; text p17 | yes | yes | yes (No, and lasso drives weights to exactly zero; Table 3.5.1 p. 18) |
| C9 | 1 | calculation | In the medical test example, if the disease affected 2% of the population instead of 1%, what share of the positive results would be true cases? | The share of positive results that are true cases would be about 27.9412% (190 true positives out of 680 total positives).  Working (calculated in Python): true positives: 0.95 × 200 = 190; false positives: 0.05 × 980... | text p11 | yes | yes | yes (27.9412% (190 of 680); corrected once: the first reply used a name (0.95*ill)) |
