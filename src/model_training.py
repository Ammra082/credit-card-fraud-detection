"""Candidate models. Only the logistic challenger resamples observations."""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from src.feature_engineering import run_feature_engineering

SEED = 42


def candidate_models(y_train):
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    models = {
        "Logistic": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Logistic + SMOTE": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(
            n_estimators=100, max_depth=10, min_samples_split=5,
            class_weight="balanced", n_jobs=3, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1, tree_method="hist",
            scale_pos_weight=float(ratio), eval_metric="aucpr", n_jobs=3, random_state=SEED),
    }
    for name, estimator in models.items():
        steps = [("features", FunctionTransformer(run_feature_engineering, validate=False))]
        if isinstance(estimator, LogisticRegression):
            steps.append(("scaler", StandardScaler()))
        if name == "Logistic + SMOTE":
            steps.append(("oversample", SMOTE(sampling_strategy=0.1, random_state=SEED)))
        yield name, Pipeline([*steps, ("model", estimator)])
