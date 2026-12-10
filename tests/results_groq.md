| Category | Questions | Answer correct | Source correct |
|---|---|---|---|
| text | 5 | 5 | 5 |
| table | 5 | 5 | 5 |
| figure | 5 | 5 | 5 |
| calculation | 5 | 4 | 5 |
| not_in_book | 5 | 5 | 5 |
| **all** | 25 | 24 | 25 |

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
