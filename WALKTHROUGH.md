# From a fraud classifier to a review decision

Use these steps to follow the experiment from the raw data to the recommendation. For each step, try answering the question before opening the linked file. The commands below assume an activated Python environment with the packages in [requirements.txt](requirements.txt).

## 1. What is a successful investigation queue?

The old experiment evaluated the default classifier decision. Each model could generate a different volume of alerts. A team with a fixed number of investigators needs an equal-workload comparison.

The primary question is how many labelled frauds fall within the highest-scored 50 transactions per 10,000 in one batch. This hypothetical capacity translates to floor(92,576 × 50 / 10,000) = 462 test alerts. At fixed capacity and prevalence, maximizing frauds caught also maximizes precision and recall. Average precision breaks ties on validation. Equal scores keep chronological order followed by source row order.

Open [the dashboard](reports/dashboard.html) and try 25, 50 and 100 with the same model. The second 231 reviews produce four additional hits. Expanding again from 462 to 925 reviews produces only one additional hit. This observation belongs to the test batch. A new pilot should validate the tradeoff.

## 2. Can future observations influence the model?

Read [data_loader.py](src/data_loader.py) and [experiment.py](src/experiment.py). The older version fitted an amount scaler globally, allowed global median imputation and shuffled transactions across time. It applied SMOTE after splitting, which was already the right side of the boundary.

The revised loader checks required columns, finite values, nonnegative amounts and binary labels. Missing data fails validation so a missing label can never be filled with a median. The run keeps timestamps together, fits only on the first day and uses later data for validation and testing. Repeated rows have the same time and cannot cross these windows. The test-only duplicate check leaves the original trained pipeline unchanged.

**Try it.** In [the feature tests](tests/test_feature_engineering.py), test amounts are set to one million. The fitted scaler still stores the training mean. If it learned from test data, this check would fail.

## 3. What can SQL tell us before fitting?

Run `python -m src.sql_analysis`. Read [the SQLite runner](src/sql_analysis.py), [training summaries](sql/extract_transactions.sql) and [window functions](sql/feature_aggregations.sql).

The previous rolling frame included both the 100 preceding rows and the current row, so it could contain 101 observations. The new frame ends one row before the current record. A separate transaction ID gives a consistent order when timestamps tie. The first row has zero prior observations and an undefined prior mean. Rolling features describe the whole stream because card IDs are unavailable.

**Try it.** Compare two quantities in [the amount report](reports/amount_summary.csv). Transactions under 10 contributed 141 of the 281 training frauds. The fraud rate within that band was only 141 / 48,397, or about 0.29%. The two fractions answer different questions.

## 4. Why compare four pipelines?

Read [features](src/feature_engineering.py) and [model training](src/model_training.py). The model matrix contains 28 supplied PCA components, amount, log amount, two cyclical elapsed-time features, three interactions and a magnitude. The time origin is unknown, so the code avoids interpreting an elapsed hour as local nighttime.

- Weighted logistic regression is the simple baseline. Standardization happens inside its training pipeline.
- Logistic regression with SMOTE uses the same features and training-only scaler. Synthetic observations bring the minority count to 10% of the majority count. Class weighting is disabled for this candidate.
- Random forest uses balanced weights. XGBoost uses the negative-to-positive ratio from training only. The trees do not require standardization.

SMOTE interpolates in feature space. An interpolated value can violate a derived feature relationship, and the synthetic samples do not represent verified transactions. Retain the weighted baseline. The two logistic methods tie on final fraud count at 50 per 10,000, so the test results do not establish an advantage for SMOTE.

## 5. How was the model selected?

Run `python -m src.experiment`. Inspect [the selection rule](src/evaluation.py) and [recorded validation metrics](reports/all_metrics.json).

Validation contains 96 frauds and allows 237 reviews. Logistic regression with SMOTE found 84, weighted logistic regression 82, XGBoost 81 and random forest 80. The pipeline and validation cutoff were saved before scoring the test set. The code also computes test metrics for all candidates for comparison. It never switches to the best test performer.

A fixed validation cutoff of about 0.4116 lets transactions be flagged individually. It selected 464 test records rather than the 462 available places. Ranking enforces capacity only once the batch is known. A real-time system would need a queue policy, staffing schedule and realistic delays.

## 6. How do the results reconcile?

Run `python -m src.report`. This regenerates the dashboard, CSVs and figures without fitting new models. It checks that the saved pipeline reproduces the selected model's scores and verifies each candidate's metrics.

| At 50 reviews per 10,000 | Fraud | Legitimate | Total |
|---|---:|---:|---:|
| Reviewed | 97 | 365 | 462 |
| Outside the queue | 18 | 92,096 | 92,114 |
| Total | 115 | 92,461 | 92,576 |

- Recall is 97 / 115 = 84.35%. This is the share of frauds that reached investigators.
- Precision is 97 / 462 = 21.00%. This is the share of reviews that corresponded to fraud.
- Average precision is 0.779 over the ranking. It is a different quantity from precision at this one capacity.
- The missed frauds total 3,502.82 in recorded transaction amounts. These values do not establish actual losses or recovery.
- [SHAP](reports/figures/shap.png) uses the fitted logistic model, a training background and test examples. The code checks that the contributions plus the baseline reconstruct its decision score. The units are logit contributions, not probability points.

The earlier 0.98 ROC-AUC and 81% recall described a different split, feature set and decision rule. Do not attribute a change in scores solely to leakage or claim the new model improved recall by subtracting the old number.

## 7. Can another analyst check this?

Run `python -m pytest -q` from the root. The tests cover input validation, split boundaries, train-only transformations, model serialization, SQL windows, score ties, validation selection, confusion counts and consistency across JSON, CSV and HTML.

[The full script](notebooks/01_eda_and_modeling.py) runs steps 3, 5 and 6. The input fingerprint is stored in the metrics. Recheck the report and README whenever the data or modeling assumptions change. Do not commit the raw file, unaggregated scores or binary models.

## 8. What would change the recommendation?

Collect later periods with time-stamped fraud confirmations, investigation outcomes and recovery data. Train only on labels available at each historical cutoff. Compare fixed queues in rolling windows. Monitor precision, missed amount, queue length, time to decision and customer complaints. Determine whether four extra cases in this batch would justify 231 more reviews using actual recovery and operating costs.

**Interview summary**

> I compared four fraud detection pipelines under the same staffing constraint. I fitted preprocessing on the first day and chose a model on the next 12 hours. On the final 92,576 transactions, the selected queue captured 97 of 115 frauds in 462 reviews. A queue half that size captured 93. I would test both capacities over a longer period because two days cannot establish how often the extra reviews pay for themselves.
