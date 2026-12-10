| Category | Questions | Auto: answer | Auto: source | Manual: answer correct |
|---|---|---|---|---|
| table | 1 | 1 | 1 | 1 |
| calculation | 4 | 3 | 3 | 3 |
| **all** | 5 | 4 | 4 | 4 |

| ID | Try | Type | Question | Answer (shortened) | Sources | Auto: answer | Auto: source | Manual |
|---|---|---|---|---|---|---|---|---|
| A3 | 1 | calculation | House-price model: 70 m², 5 years old. Price? | Using the house-price model with an intercept of 40, a weight of 2.1 on area, and a weight of -1.5 on age, the predicted price for a 70 m2 house aged 5 years is 179.5 thousand dollars ($179,500).  Working (calculated ... | text p16; text p19 | yes | yes | yes (179.5 thousand dollars ($179,500) with the working; also cites the chapter 3 exercise on p. 19) |
| C2 | 1 | calculation | The fraud model's threshold is lowered and it now flags 300 transactions, 95 of them fraudulent. What are its precision and recall? | The precision is 31.6667% (95) and the recall is 95% (95), taking the total number of fraudulent transactions (100) from the fraud model example.  Working (calculated in Python): precision: 95 / 300 = 0.3167 ratio; pr... | text p28; text p26 | yes | yes | yes (precision 31.6667% and recall 95% are right; the model's own '(95)' after each is clumsy but not wrong; repaired once) |
| C8 | 1 | calculation | What is the value of the sigmoid function at z = -1? | The value of the sigmoid function at z = -1 is 0.2689.  Working (calculated in Python): sigmoid val: 1 / (1 + exp(1)) = 0.2689. | formula p20 | yes | yes | yes (0.2689) |
| C9 | 1 | calculation | In the medical test example, if the disease affected 2% of the population instead of 1%, what share of the positive results would be true cases? | ERROR: The language model's answer could not be checked (the calculation 'ill_pos' = ill * 0.95 could not be done: names such as 'ill' are not allowed; write the numbers themselves). Please try again. | - | NO | NO | NO (no usable answer: the first reply had no in_book field, the corrected one used a name (ill * 0.95); controlled 503) |
| B3 | 1 | table | What is the output range of the tanh activation function? | The tanh activation function has an output range of −1 to 1. | Table 8.2.1 p40 | yes | yes | yes (-1 to 1, Table 8.2.1) |
