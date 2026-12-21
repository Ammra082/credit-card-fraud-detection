# How many credit card alerts are worth reviewing?

**Ammara Tariq** · Data science case study · Python, SQL, scikit-learn, XGBoost and SHAP

If a fraud team can investigate **50 transactions per 10,000**, which ones should it review? I ranked transactions in a historical batch and measured how much fraud the queue contained at different staffing levels.

In the final 12 hours, the selected model flagged **97 of 115 frauds** in 462 reviews. Cutting the queue to 231 reviews still surfaced 93. The second half of the queue contained four frauds and 227 legitimate payments.

![Review workload against labelled frauds found](reports/figures/review_capacity.png)

**[Open the live fraud dashboard](https://my-portfolio-beryl-five-95.vercel.app/fraud-review.html)** &nbsp;|&nbsp; [Portfolio](https://my-portfolio-beryl-five-95.vercel.app/)

Switch models and budgets, then try different review costs. For offline use, download [the standalone HTML file](reports/dashboard.html) and open it in a browser.

[Model comparison](reports/model_comparison.csv) · [All metrics](reports/all_metrics.json) · [Technical walkthrough](WALKTHROUGH.md)

## The decision

Start with a pilot comparing 25 and 50 reviews per 10,000 on fresh data. Measure review time, confirmed recoveries and customer disruption before staffing the larger queue. These are hypothetical capacity limits. No payments were actually blocked.

| Reviews per 10,000 | Cases reviewed | Fraud found | False alerts | Fraud missed | Precision | Recall |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 231 | 93 | 138 | 22 | 40.3% | 80.9% |
| **50** | **462** | **97** | **365** | **18** | **21.0%** | **84.3%** |
| 100 | 925 | 98 | 827 | 17 | 10.6% | 85.2% |

At a hypothetical cost of 4 units per review, the extra 231 reviews cost 924 units. The four additional frauds would each need to yield **231 units in average net recovery** to break even before customer friction. Actual recovery and operating costs are unknown.

## What I tested

The [ULB credit card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains 284,807 transactions over about two days in September 2013, including 492 frauds (0.173%). A classifier that always predicts legitimate would be 99.83% accurate and catch zero frauds.

| Elapsed hours | Role | Transactions | Frauds |
|---|---|---:|---:|
| 0 to under 24 | Fit transformations and models | 144,786 | 281 |
| 24 to under 36 | Choose a model and score cutoff | 47,445 | 96 |
| 36 onward | Evaluate the frozen selection | 92,576 | 115 |

I compared four pipelines at the same review capacity. The selection rule was most validation frauds caught in the highest-scored 0.5% of records, with validation average precision as a tiebreaker. The validation queue held 237 transactions. Models were kept fixed for the test period.

| Pipeline | Validation frauds caught | Test frauds caught | Test average precision | Test ROC-AUC |
|---|---:|---:|---:|---:|
| Weighted logistic regression | 82 | 97 | 0.710 | 0.965 |
| **Logistic regression + SMOTE** | **84** | **97** | **0.779** | **0.958** |
| Balanced random forest | 80 | 94 | 0.791 | 0.970 |
| Weighted XGBoost | 81 | 91 | 0.760 | 0.968 |

The two logistic pipelines tied on test catches. Random forest ranked best by test average precision across thresholds. At the chosen workload it found three fewer frauds. The differences are small enough to warrant further testing.

![Precision versus recall across four models](reports/figures/precision_recall.png)

## What the errors reveal

- **Queue size and thresholds answer different questions.** Retrospective ranking guarantees the review cap. Applying the validation score cutoff of 0.4116 to individual test records produced 464 alerts and 97 hits. A fixed cutoff can exceed a staffing limit. Scores are uncalibrated.
- **The misses deserve attention.** Median transaction amount was 21.21 among the 18 missed frauds and 4.69 among the 97 flagged frauds. Counting cases and minimizing financial exposure can lead to different decisions. [Error breakdown](reports/error_analysis.csv)
- **Duplicate sensitivity.** With 378 repeated test rows excluded and the same fitted model, the queue contained 96 of 114 frauds in 460 reviews (84.2% recall). The main run keeps all records because there is no purchase identifier to resolve repeats.
- **Exploration.** In the first day, 141 of 281 frauds involved amounts below 10, though that band accounted for about a third of transactions. See [amount bands](reports/amount_summary.csv), [elapsed hours](reports/hourly_summary.csv) and [prior transaction windows](sql/feature_aggregations.sql). SQL is exploratory and separate from the Python features.

## What influenced the scores?

![Mean absolute SHAP contributions for the selected model](reports/figures/shap.png)

V4, V14 and V12 had the largest average absolute contributions in a seeded sample of 1,000 test rows. The features are anonymized PCA components. Attributions describe the model's score, and the independent-feature assumption can redistribute importance among correlated inputs. They cannot identify a particular merchant or establish a cause.

## Reproduce the analysis

Use Python 3.10 on a 64-bit system. From the project root, put the original Kaggle file at `data/creditcard.csv`. Its SHA-256 fingerprint is in [the metrics file](reports/all_metrics.json). No dataset or executable model is distributed.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe notebooks/01_eda_and_modeling.py
```

On Linux or macOS, use `.venv/bin/python` in place of the Windows environment path. Tests use small synthetic inputs and the published reports. Training requires the original data. The script runs SQLite summaries, fits the pipelines and writes the charts, CSVs and offline dashboard into `reports/`. The model with its preprocessing and score cutoff, plus unaggregated scores, stay under ignored `artifacts/`. Only load artifacts generated locally from trusted code.

## Limits and next experiment

Two days cannot establish seasonal stability. The source gives elapsed time but no local clock, cardholder identity, review labels as they arrived, dispute delays or actual costs. The evaluation assumes immediate labels at each split. Features inherited from prior exploratory work on this public dataset also limit how independent the holdout can be. A stronger follow-up would use later weeks, realistic label delays and a rolling review queue. Treat the budget comparisons as exploratory until replicated.

Code licence — MIT, as stated in the original repository. The source dataset has separate terms.
