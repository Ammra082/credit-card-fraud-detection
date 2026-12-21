"""Batch ranking metrics and a separate frozen-threshold policy."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

BUDGETS = (5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 200)
PRIMARY = 50


def ranking(scores):
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per row")
    return np.argsort(-scores, kind="stable")


def capacity(n, budget):
    if not 0 <= budget <= 10000:
        raise ValueError("Budget must be between 0 and 10,000")
    return n * budget // 10000


def counts(y, selected):
    y = np.asarray(y)
    tp = int(y[selected].sum())
    k = len(selected)
    positives = int(y.sum())
    return dict(reviews=k, caught=tp, false_alerts=k - tp, missed=positives - tp,
                true_negatives=len(y) - positives - k + tp,
                precision=tp / k if k else 0., recall=tp / positives if positives else 0.)


def evaluate(y, scores):
    if len(y) != len(scores) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected aligned scores and both binary labels")
    order = ranking(scores)
    return dict(average_precision=float(average_precision_score(y, scores)),
                roc_auc=float(roc_auc_score(y, scores)),
                budgets={str(b): counts(y, order[:capacity(len(y), b)]) for b in BUDGETS})


def choose(validation):
    def key(name):
        metrics = validation[name]
        return metrics["budgets"][str(PRIMARY)]["caught"], metrics["average_precision"]
    return max(validation, key=key)


def validation_cutoff(scores):
    # Inclusive threshold. Unlike top-k, tied scores can increase workload.
    k = capacity(len(scores), PRIMARY)
    if not k:
        raise ValueError("Validation batch too small for this review budget")
    return float(np.asarray(scores)[ranking(scores)[k - 1]])
