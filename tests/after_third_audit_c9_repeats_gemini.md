| Category | Questions | Auto: answer | Auto: source | Manual: answer correct |
|---|---|---|---|---|
| calculation | 3 | 3 | 3 | 2 |
| **all** | 3 | 3 | 3 | 2 |

| ID | Try | Type | Question | Answer (shortened) | Sources | Auto: answer | Auto: source | Manual |
|---|---|---|---|---|---|---|---|---|
| C9 | 1 | calculation | In the medical test example, if the disease affected 2% of the population instead of 1%, what share of the positive results would be true cases? | In the medical-test example with a population of 10 000, 2% of people (200) are ill and 95% of them (190) test positive. For the 9 800 healthy people (9 100 * 0 or 9 800 * 0.05), 5% (490) wrongly test positive. Out of... | text p11 | yes | yes | NO (27.9412% is right, but the model wrote a garbled aside '(9 100 * 0 or 9 800 * 0.05)' in the text; repaired once (round())) |
| C9 | 2 | calculation | In the medical test example, if the disease affected 2% of the population instead of 1%, what share of the positive results would be true cases? | If the disease affected 2% of the population instead of 1%, using 10000 people, about 200 are ill and 190 of them test positive, while of the 9800 healthy people, about 490 also test positive. So of the 680 positive r... | text p14; text p11 | yes | yes | yes (27.9412%, repaired once (round())) |
| C9 | 3 | calculation | In the medical test example, if the disease affected 2% of the population instead of 1%, what share of the positive results would be true cases? | In the medical-test example, if the disease affects 2% of the population instead of 1%, then out of 10 000 people, about 200 are ill and 190 of them test positive; of the 9800 healthy people, about 490 also test posit... | text p11 | yes | yes | yes (27.9412%, repaired once (round())) |
