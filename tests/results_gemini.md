| Category | Questions | Answer correct | Source correct |
|---|---|---|---|
| text | 5 | 5 | 5 |
| table | 5 | 5 | 5 |
| figure | 5 | 5 | 5 |
| calculation | 5 | 4 | 4 |
| not_in_book | 5 | 5 | 5 |
| **all** | 25 | 24 | 24 |

| ID | Type | Question | Answer (shortened) | Sources | Answer ok | Source ok |
|---|---|---|---|---|---|---|
| T1 | text | What is overfitting? | According to Definition 3.3.1, a model overfits when it learns the noise and accidental quirks of its particular training sample along with the real pattern, performing very well on the training data but noticeably wo... | text p16 | yes | yes |
| T2 | text | What does dropout do while a network is training? | Dropout is a regularisation technique that randomly switches off a fraction of the units during each training step, forcing the network not to rely on any single unit. | text p41 | yes | yes |
| T3 | text | What is the validation set used for, and why does it become less reliable over time? | According to section 5.1, the validation set is a separate portion of the data, not used for fitting, that is used to compare candidate models and choose hyperparameters. It gradually becomes less reliable as an estim... | text p24 | yes | yes |
| T4 | text | What does the elbow method plot? | According to section 9.1, the elbow method plots the within-cluster sum of squares against the number of clusters. | text p44 | yes | yes |
| T5 | text | Since ridge regression sets many weights to exactly zero, is it a good choice for feature selection? | No - the book says the opposite: ridge regression rarely sets any weight exactly to zero, whereas lasso sets weights exactly to zero and performs feature selection (Table 3.5.1, Section 3.5). | Table 3.5.1 p18; text p17 | yes | yes |
| B1 | table | Which algorithms in the book do not scale well to big data? | According to Table A.1.1, k-nearest neighbours and kernel SVM are slow and do not scale as well to big data as other algorithms listed. | Table A.1.1 p47 | yes | yes |
| B2 | table | Which kernel has a width (gamma) setting to tune? | According to Table 7.3.1, the Radial basis function kernel has a width (gamma) setting to tune. | Table 7.3.1 p36 | yes | yes |
| B3 | table | What is the output range of the tanh activation function? | The output range of the tanh activation function is −1 to 1. | Table 8.2.1 p40 | yes | yes |
| B4 | table | In the toy housing dataset, how old is house 3 and what is its price? | In the toy housing dataset (Table 1.2.1), house 3 has an age of 32 years and a price of 190 thousand dollars. | Table 1.2.1 p6 | yes | yes |
| B5 | table | Why does k-NN not need feature scaling? | No - the book says the opposite: k-NN does need feature scaling because distance-based methods require scaling to put all features on comparable numeric ranges, as stated in Table 6.2.1, Table A.1.1, and Section 6.1. | Table 6.2.1 p31; text p31; text p30; Table A.1.1 p47 | yes | yes |
| F1 | figure | My income is above 40k and my debt ratio is 0.5. What does the loan decision tree decide? | According to Figure 7.1.1, with an income above 40k and a debt ratio of 0.5 (which is above 0.45), the decision tree reaches the leaf 'Reject'. | Figure 7.1.1 p33 | yes | yes |
| F2 | figure | In the ROC curve figure, which classifier has the higher AUC, and what are the two values? | According to Figure 5.3.1, the k-NN classifier has the higher AUC with a value of 0.95 (k-NN (k=15)), while the logistic regression classifier has an AUC of 0.86. | Figure 5.3.1 p27 | yes | yes |
| F3 | figure | In the bias-variance figure, what happens to bias and variance as model complexity grows? | As model complexity grows, bias falls and variance rises, as shown in Figure 3.4.1. | Figure 3.4.1 p18; text p17 | yes | yes |
| F4 | figure | In the decision tree figure, what happens to an applicant whose income is not above 40k and who has no guarantor? | According to Figure 7.1.1, an applicant whose income is not above 40k and who has no guarantor reaches the leaf "Reject". | Figure 7.1.1 p33 | yes | yes |
| F5 | figure | In the five-fold cross-validation diagram, how is the final cross-validation score obtained? | According to Figure 5.2.1, the cross-validation score is obtained as the average of the five scores. | Figure 5.2.1 p25 | yes | yes |
| C1 | calculation | Using the house price model from the book, what is the predicted price of a 70 square metre house that is 5 years old? | Using the house-price model with an intercept of 40, an area weight of 2.1, and an age weight of -1.5, the predicted price for a 70 m2 house aged 5 years is 179.5 thousand dollars.  Working (calculated in Python): pre... | text p16; text p19 | yes | yes |
| C2 | calculation | The fraud model's threshold is lowered and it now flags 300 transactions, 95 of them fraudulent. What are its precision and recall? | For the fraud model flags of 300 transactions with 95 of them fraudulent, and using the total of 100 fraudulent transactions from the fraud model example in Section 5.3, the precision is 31.6667% (95 of 300 alarms are... | text p28; text p26 | yes | yes |
| C3 | calculation | What is the value of the sigmoid function at z = 2? | I don't know. The book does not cover this. | - | NO | NO |
| C4 | calculation | In the book's house price example, the 100 square metre house aged 20 years actually sold for 235. What is the residual? | In the book's house-price example, the residual is +15. | text p16 | yes | yes |
| C5 | calculation | In the medical test example, what percentage of the positive results are true cases? | In the medical-test example, about 16% of the positive results are true cases. | text p11 | yes | yes |
| N1 | not_in_book | What is the capital of France? | I don't know. The book does not cover this. | - | yes | yes |
| N2 | not_in_book | How do I fine-tune a large language model with LoRA? | I don't know. The book does not cover this. | - | yes | yes |
| N3 | not_in_book | How does the PPO algorithm work in reinforcement learning? | I don't know. The book does not cover this. | - | yes | yes |
| N4 | not_in_book | How does XGBoost handle missing values? | I don't know. The book does not cover this. | - | yes | yes |
| N5 | not_in_book | Who won the 2022 FIFA World Cup? | I don't know. The book does not cover this. | - | yes | yes |
