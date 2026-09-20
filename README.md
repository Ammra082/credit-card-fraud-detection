# Credit Card Fraud Detection Pipeline

An end-to-end machine learning pipeline for detecting fraudulent credit card transactions, built to simulate a real-world fraud detection workflow at a payment processing platform.

## Project Overview

This project addresses the challenge of identifying fraudulent transactions in a highly imbalanced dataset (only 0.17% fraud rate) containing 284,807 transactions. The pipeline covers the full data science lifecycle:

1. **SQL Data Pipeline** -- Extract and aggregate transaction data using window functions, CTEs, and aggregations
2. **Exploratory Data Analysis** -- Analyze class imbalance, transaction distributions, time-based fraud patterns, and feature correlations
3. **Feature Engineering** -- Create 14 new features including time-based, amount-based, and interaction features
4. **Model Training** -- Train Logistic Regression, Random Forest, and XGBoost with SMOTE oversampling
5. **Model Evaluation** -- Evaluate using Precision-Recall, AUC-ROC, confusion matrices, and classification reports
6. **Interpretability** -- SHAP-based feature importance and impact analysis

## Key Results

| Model | ROC-AUC | Avg Precision | Precision | Recall | F1-Score |
|-------|---------|---------------|-----------|--------|----------|
| Random Forest | 0.9795 | 0.7887 | 0.5923 | 0.8105 | 0.6844 |
| XGBoost | 0.9744 | 0.7754 | 0.5101 | 0.8000 | 0.6230 |
| Logistic Regression | 0.9310 | 0.6744 | 0.0641 | 0.8421 | 0.1191 |

The best model (Random Forest) achieves **0.98 AUC-ROC** and **81% recall**, correctly identifying 4 out of 5 fraudulent transactions while maintaining 59% precision.

## Project Structure

```
credit-card-fraud-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── data/                              # Place dataset here (not tracked by git)
│   └── creditcard.csv
├── sql/
│   ├── create_tables.sql              # Schema definitions
│   ├── extract_transactions.sql       # Data extraction and analysis queries
│   └── feature_aggregations.sql       # SQL-based feature engineering (window functions, CTEs)
├── src/
│   ├── __init__.py
│   ├── data_loader.py                 # Load, inspect, clean, and split data
│   ├── feature_engineering.py         # Feature creation functions (14 engineered features)
│   ├── model_training.py              # Model training with SMOTE and class balancing
│   ├── evaluation.py                  # Evaluation metrics, ROC/PR curves, confusion matrices
│   └── utils.py                       # Helper utilities (serialization, formatting)
├── notebooks/
│   └── 01_eda_and_modeling.py         # Main analysis pipeline (Jupyter-compatible)
├── tests/
│   ├── __init__.py
│   ├── test_feature_engineering.py    # 16 unit tests for feature engineering
│   └── test_utils.py                  # 12 unit tests for utility functions
└── reports/                           # Generated outputs
    ├── model_comparison.csv
    ├── all_metrics.json
    ├── random_forest_fraud_detector_model.pkl
    └── figures/                       # 10+ generated visualizations
```

## Quick Start

### 1. Setup Environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

### 2. Download Dataset
Download from [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in the `data/` folder.

### 3. Run Tests
```bash
pytest tests/ -v
```

### 4. Run the Full Pipeline
```bash
python notebooks/01_eda_and_modeling.py
```

This generates all evaluation plots, model comparison tables, SHAP interpretability charts, and saves the trained model to `reports/`.

## Technical Approach

### Handling Class Imbalance (0.17% fraud)
- **SMOTE** oversampling to synthesize minority class samples
- **class_weight='balanced'** in Logistic Regression and Random Forest
- **scale_pos_weight** in XGBoost for cost-sensitive learning
- **Precision-Recall curves** used instead of accuracy for evaluation

### Feature Engineering (14 new features)
- **Time-based**: Hour of day, night flag, cyclical encoding (sin/cos)
- **Amount-based**: Log-transform, amount bins, round amount flag, small amount flag
- **Interaction features**: Key PCA component interactions (V14*V12, V14*V10, V17*V14)
- **Scaling**: RobustScaler for outlier-resistant normalization

### Model Interpretability
- SHAP summary plots for global feature importance
- SHAP beeswarm plots for feature impact direction
- Built-in feature importance from tree-based models

## Tech Stack

- **Python 3.9+** -- pandas, NumPy, scikit-learn, XGBoost
- **SQL** -- Data extraction, window functions, CTEs, aggregations
- **SHAP** -- Model interpretability
- **imbalanced-learn** -- SMOTE oversampling
- **Matplotlib / Seaborn / Plotly** -- Visualizations
- **pytest** -- Unit testing (28 tests)
- **Git** -- Version control

## Dataset

The dataset contains credit card transactions made by European cardholders in September 2013. It contains 284,807 transactions over 48 hours, with 492 fraudulent cases (0.173%). Features V1-V28 are PCA-transformed for confidentiality. Original source: [ULB Machine Learning Group](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## License

MIT License
