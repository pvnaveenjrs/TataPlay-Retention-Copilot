# Overview

This repository implements the complete Tata Play Subscriber Retention & Support Copilot. It is an offline, reproducible end-to-end pipeline covering data cleaning and SQL, churn prediction, customer segmentation, spend and revenue-at-risk modelling, support ticket language processing, policy RAG, and validated retention briefs.

Technologies: Python 3.12, pandas, NumPy, SQLite, SQL window functions, scikit-learn, Random Forest, Logistic Regression, Decision Tree, K-Means, Ridge, Lasso, joblib, Pydantic v2, LangChain Core, ChromaDB, and Sentence Transformers. Supplied `generate_data.py` and `mock_llm.py` are used unchanged.

The architecture is: raw synthetic exports -> cleaned CSV and SQLite tables -> feature engineering -> train/validation/test churn and spend models -> segment and risk outputs -> mock-LLM ticket/RAG/retention workflows -> validated JSONL and CSV deliverables.

# Reproduce

1. `python -m venv .venv`
2. `.\\.venv\\Scripts\\Activate.ps1`
3. `python -m pip install --upgrade pip`
4. `python -m pip install -r requirements.txt`
5. `python generate_data.py`
6. `python run_all.py`
7. `python -m pytest -q`

The first `generate_data.py` run printed `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.

## Interactive Dashboard

The read-only Streamlit dashboard uses the existing cleaned datasets, saved model artifacts, and generated outputs. It does not rerun or modify the capstone pipeline. From the project root, install the dashboard dependencies and launch it:

1. `python -m pip install -r requirements.txt`
2. `python -m streamlit run dashboard.py`

The dashboard reports missing or empty project artifacts instead of substituting sample data. Full-population churn and revenue-at-risk views use the saved churn and Ridge spend models; the generated priority list remains the saved top-15 test-cohort output. Revenue at risk is an estimated one-cycle exposure, not realized financial loss. Ticket, RAG, and retention outputs are from the project's offline mock-LLM workflows.

# Part A

## Audit

| Table | Rows | Columns | Exact duplicate rows |
|---|---:|---:|---:|
| Raw subscribers | 2,415 | 17 | 15 |
| Raw recharges | 13,055 | 6 | 60 |

Subscriber audit: 99 blank ages, 116 blank payment modes, 516 blank next-cycle recharge amounts, 2,400 distinct subscriber IDs, 22 raw city spellings, 6 raw auto-renew spellings, and 6 ages outside 10-100. The raw recharge audit found 12,995 distinct recharge IDs, 366 non-numeric amount values, 6 raw status spellings, and 10 orphan subscriber IDs.

| Subscriber column | Missing count | Missing percent |
|---|---:|---:|
| age | 99 | 4.10% |
| payment_mode | 116 | 4.80% |
| next_cycle_recharge_inr | 516 | 21.37% |
| All other subscriber columns | 0 | 0.00% |

| Recharge column | Missing count | Missing percent |
|---|---:|---:|
| recharge_id | 0 | 0.00% |
| subscriber_id | 0 | 0.00% |
| recharge_date | 0 | 0.00% |
| amount_inr | 0 | 0.00% |
| status | 0 | 0.00% |
| channel | 0 | 0.00% |

No missing values were filled during Part A. Missing-age, payment-mode and next-cycle values remain missing so imputation can occur only inside the Part B training pipeline.

## Cleaning

The 15 duplicate subscriber rows and 60 duplicate recharge rows were removed. The 10 orphan recharge rows were removed. City and auto-renew values were normalized; invalid ages 0, -1, 150 and 999 were converted to missing. The clean result is 2,400 subscribers and 12,985 recharges. The 364 malformed recharge amounts were rebuilt from the subscriber's monthly recharge amount. Status counts are success 11,442, failed 1,422, pending 121. The successful total is INR 6,457,573.

City counts: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156. Auto-renew counts: No 1,355 and Yes 1,045. Clean age missing 104, payment mode missing 114, and churned subscribers 514 (21.42%).

## SQLite and SQL

| Plan | Revenue INR | Average INR | Distinct subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

The Premium row also agrees with a pandas `groupby` on successful recharges joined to subscriber plan IDs.

Q2 returned 76 subscribers with no successful recharge, of whom 68 have tenure 0. An inner join silently discards these subscribers because there is no matching recharge row; a left join preserves the subscriber and the `IS NULL` test identifies them.

Q3 rank-one subscriber counts: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. `ROW_NUMBER() = 1` is exactly 1 in every city. Kolkata's first four rows are TP00074 (6,876, RANK 1, DENSE_RANK 1, ROW_NUMBER 1), TP00917 (6,876, 1/1/2), TP00143 (6,582, 3/2/3), and TP01355 (6,582, 3/2/4). For "top spender per city" use `ROW_NUMBER()` when exactly one winner per city is required; RANK and DENSE_RANK can return ties and therefore multiple winners.

Q4 returned 5 successful recharges for TP00010 and a final running total of INR 2,490.

# Part B

## Problem framing

| Question | Answer |
|---|---|
| Decision | Identify subscribers likely to cancel before April 2026 |
| Actor/action | Retention desk offers a targeted retention action |
| Target | `churned` |
| Target type | Binary category (0/1) |
| Wrong prediction cost | Missed churner: INR 1,200; needless offer: INR 300 |

The class balance is 514 churners out of 2,400 subscribers (21.42%). The set sizes are 1,440 train, 480 validation, and 480 test, with 308, 103, and 103 churners respectively. Training is used to fit preprocessing and models, validation is used for model comparison and threshold selection, and test data is used once for final evaluation.

The modelling table contains the 12 required numeric features and 4 categorical features. `recency_days` is missing for 76 subscribers.

## Leakage

| Random Forest features | Accuracy | Churn F1 |
|---|---:|---:|
| With `closure_request_logged` and `next_cycle_recharge_inr` | 0.981 | 0.958 |
| Without leakage columns | 0.814 | 0.516 |

The leaky score relies on fields observed only after leaving and cannot work at prediction time. Shipping it would also create an apparently strong model with no operational value.

The fitted preprocessing produced 31 output columns. Median age was 38.0. Training tenure mean was 22.65 versus the full-data mean 22.46 because the scaler and imputer fit only 1,440 training rows. The transformed training matrix has no missing values.

## Baselines and simple models

| Model | Accuracy / train accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority stays | 0.785 | 0.000 | 0.000 | 0.000 |
| LogisticRegression | 0.833 | 0.646 | 0.495 | 0.560 |
| DecisionTree, unrestricted | 1.000 train | - | - | 0.459 validation |
| RandomForest | 1.000 train | - | - | 0.514 validation |

Decision-tree depth sweep:

| Depth | Training accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.857 | 0.468 |
| 5 | 0.882 | 0.512 |
| 6 | 0.898 | 0.545 |
| 7 | 0.912 | 0.536 |
| 8 | 0.926 | 0.520 |
| 9 | 0.943 | 0.487 |
| 10 | 0.957 | 0.463 |

The widening training-validation gap shows overfitting. A greedy unrestricted tree keeps splitting training errors until they disappear, while isolated validation patterns remain harder to generalize.

## Cross-validation

| Model | Combinations | Fits | Best parameters | Mean CV F1 | CV standard deviation |
|---|---:|---:|---|---:|---:|
| Logistic regression | 5 | 25 | C=100 | 0.507 | 0.035 |
| Random forest | 45 | 225 | n_estimators=100, max_depth=8, max_features=5 | 0.439 | 0.061 |

Logistic regression is more consistent across folds because its lower standard deviation indicates less sensitivity to the fold assignment.

## Threshold and test evaluation

| Model | Validation threshold | Validation cost | TN | FP | FN | TP | Precision | Recall | F1 | Test cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random forest | 0.30 | INR 53,100 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | INR 54,900 |
| Logistic regression | 0.20 | INR 56,400 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | INR 51,000 |

No-action cost is INR 123,600; offer-everybody cost is INR 113,100.

Random forest was selected from validation cost, because its validation cost is lower and it provides probability-based ranked alerts. Logistic regression has better recall and explainability, but random forest is the better validation-cost choice here. The selected model costs INR 54,900, below the INR 74,160 bar, with recall 0.718 and F1 0.607.

The five strongest random-forest features were support_calls_90d (0.196), recency_days (0.091), tenure_months (0.082), n_success_6m (0.079), and hd_hours_per_week (0.067). Representative logistic coefficients include support_calls_90d +1.075 (more calls raises churn risk), tenure_months -0.511 (longer tenure lowers risk), and n_failed_6m +0.212 (failed recharges raise risk).

The selected pipeline was reloaded and reproduced the original test predictions exactly. `outputs/test_scores.csv` has 480 rows. No imputer, scaler, encoder or threshold search saw test rows: train was used for fitting and grid search, validation was used for threshold selection, and test was used only after selection.

# Part C

## K-Means

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3728.2 | 0.420 |
| 3 | 2812.96 | 0.346 |
| 4 | 2193.93 | 0.340 |
| 5 | 1781.09 | 0.343 |
| 6 | 1502.48 | 0.344 |
| 7 | 1292.83 | 0.364 |
| 8 | 1191.42 | 0.336 |

K=8 necessarily has lower inertia because more clusters fit points more closely. K=2 has the best silhouette, but silhouette and inertia alone do not determine a useful retention taxonomy. K=4 was selected as the first stable elbow point that separates Premium, Core, Budget, and At-Risk behaviours.

## Segment profiles

| Segment | Size | Mean tenure | Mean weekly hours | Mean monthly INR | Churn rate |
|---|---:|---:|---:|---:|---:|
| Budget Viewers | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| Core Subscribers | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | 942.32 | 10.63% |
| At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

Premium is the highest monthly-recharge segment and At-Risk is the highest-churn segment. Cluster IDs are labels, not rankings.

The hand-assigned subscriber (tenure 4, viewing 15, recharge 520) scaled to [-1.2063, -0.3226, -0.1429]. Euclidean distances to IDs 0-3 were 1.7083, 2.0937, 3.1170, and 0.1529. It is nearest to At-Risk, and `kmeans.predict()` agrees.

## Spend and stability

| Model | Best alpha | CV R2 | Test R2 | MAE INR | RMSE INR |
|---|---:|---:|---:|---:|---:|
| Linear Regression | - | - | 0.992995 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.994115 | 0.992995 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.994121 | 0.993025 | 20.11 | 24.65 |

The exact seven spend features were monthly_recharge_inr, tenure_months, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, and support_calls_90d. Lasso zero coefficients were tenure_months, hours_watched_per_week, and channels_watched.

Five-sample population standard deviations of the standardized hours_watched_per_week coefficient: Linear Regression 1.94514; Ridge(alpha=30) 0.89552. Ridge is more stable across the subsamples.

Correlation pairs with absolute correlation above 0.9 were hours_watched_per_week vs hd_hours_per_week (0.978803), hours_watched_per_week vs sports_hours_per_week (0.946900), and hd_hours_per_week vs sports_hours_per_week (0.926689). These correlated viewing measures create redundant information and explain Lasso's feature selection behavior.

## Revenue at risk

The highest 15 test subscribers are in `outputs/retention_priority.csv`. Their combined revenue at risk is INR 8,716.53, and twelve of the 15 actually churned. This list uses labelled test subscribers for illustration and is not a forward-looking evaluation.

# Part D

## LLM client

The mock tests observed 401 for missing authorization and 404 for the wrong URL. `max_tokens=3` was represented as `finish_reason=length` under the mock's token estimator. Independent requests do not retain memory; earlier messages within one request remain available to the mock. The 30-call demonstration recovered exactly 3 429 responses and used 33 post calls, with HTTP 429 retried once under the 0.05-second exponential-backoff policy. The client payload uses model `openai/gpt-4o-mini` and mock_llm.post by default.

## Ticket classification

The 146 readable tickets were classified. Valid-label/accuracy counts were weak 0/0.000, zero-shot 146/0.842, and few-shot 146/0.973. The weak prompt emitted plain chat text rather than a valid label. The few-shot run incorrectly classified these four mixed-intent tickets:

1. `Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan.` - plan_change predicted as billing.
2. `I want to cancel my subscription because the picture keeps freezing.` - cancellation predicted as signal.
3. `Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night.` - signal predicted as cancellation.
4. `Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help.` - signal predicted as cancellation.

## Ticket extraction

Pydantic conversion demonstrations: urgency="3" converts to integer 3; urgency=9 raises ValidationError for Field constraint; category="refund" raises ValidationError for the Literal category.

All 150 tickets were written in file order. Validated records were 146: 118 on the first attempt and 28 after one retry. Manual review: 4. First-attempt failures: 28, consisting of 12 invalid JSON responses and 16 valid-JSON/schema failures. Recovered rate limits: 21 by the generated report; 31 valid records have wants_refund=true, and 75 valid records have null subscriber_id.

## Policy RAG

At 400-character chunks with 60-character overlap, Top-3 retrieval accuracy was 12/12 and Top-1 retrieval accuracy was 12/12. Answerable top-1 similarity ranged from 0.3340 to 0.6366; unanswerable similarity ranged from 0.1115 to 0.3037. The keyword baseline scored 9/12. The chosen rejection threshold is 0.32.

Repeating with chunks of 200 and overlap 30 produced 25 chunks and Top-1/Top-3 file accuracy of 12/12. For the 12 answerable questions, expected facts occurred in top-3 chunks 11 times and 8 grounded answers contained the expected fact. Grounded and ungrounded responses are in `outputs/rag_eval.csv`. Grounded responses use retrieved context only and return exactly `I don't have enough information to answer that.` for insufficient context.

## Retention copilot

The 15 priority subscribers produced 15 Pydantic-valid briefs: 14 High and 1 Medium. Action counts: free add-on 6, grace/auto-renew 4, 15% loyalty discount 4, no offer 1. Every brief identifies `retention_offers_policy.txt` as the policy source.

# Limitations and Next Steps

The data is synthetic and cannot replace real customer or policy evidence. Churn and spend labels are based on a fixed observation window, and future production use would require drift monitoring. Ticket category and policy quality depend on the supplied offline mock. The RAG corpus is small and could benefit from versioned policy documents, citations, and stronger retrieval reranking. Next steps are to add holdout temporal validation, calibration, fairness and drift checks, human review of ambiguous tickets, policy-document version control, and integration behind authenticated internal APIs.

Git submission:

`git init -b main`

`git add .`

`git commit -m "Complete Tata Play retention copilot"`

`git remote add origin <public-repository-url>`

`git push -u origin main`
