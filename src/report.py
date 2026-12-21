"""Build portfolio assets using saved scores, with no retraining."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.data_loader import INPUTS, ROOT, load_data, time_split
from src.evaluation import PRIMARY, capacity, evaluate, ranking
from src.experiment import LOCAL, REPORTS

FIG = REPORTS / "figures"
INK, TEAL, RUST, GREY = "#122e41", "#007567", "#ba4c21", "#506778"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": GREY,
                     "ytick.color": GREY, "xtick.color": GREY, "axes.edgecolor": "#dbe3e5",
                     "axes.spines.top": False, "axes.spines.right": False})


def finish(fig, name):
    fig.savefig(FIG / name, dpi=150, facecolor="white")
    plt.close(fig)


def overview(info, scores, labels):
    name = info["selected"]
    n = len(labels)
    total = int(labels.sum())
    selected = info["test"][name]["budgets"]
    start, end = selected["25"], selected["50"]
    change = end["caught"] - start["caught"]
    more = end["reviews"] - start["reviews"]
    fig, ax = plt.subplots(figsize=(10.8, 5.5))
    fig.subplots_adjust(left=.09, right=.97, bottom=.19, top=.74)
    fig.text(.045, .925, "FRAUD REVIEW     /     FINAL 12 HOURS", weight="bold", color=TEAL)
    fig.text(.045, .84, f"{more:,} more reviews surfaced {change} more frauds",
             fontsize=21, weight="bold")
    fig.text(.045, .78, f"{name}   •   {n:,} transactions   •   {total} confirmed frauds", color=GREY)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e9e9")
    order = ranking(scores[name])
    caught = np.r_[0, np.cumsum(np.asarray(labels)[order])]
    limit = selected["100"]["reviews"]
    ax.step(np.arange(limit + 1), caught[:limit+1], where="post", color=TEAL, lw=2.7)
    ax.fill_between(np.arange(limit + 1), caught[:limit+1], step="post", color=TEAL, alpha=.055)
    for key, c, offset in [("25", INK, 57), ("50", RUST, 70), ("100", INK, 55)]:
        r = selected[key]
        x, y = r["reviews"], r["caught"]
        ax.vlines(x, 0, y, linestyle=":", color=c, lw=1)
        ax.scatter(x, y, s=66, color=c, zorder=3)
        ax.text(x-9, offset, f"{y} caught\n{x} reviews", ha="right", weight="bold", color=c)
    ax.set(xlim=(0, limit*1.02), ylim=(0, total+4), ylabel="Frauds captured",
           xlabel="Transactions reviewed, highest score first", yticks=[0, 25, 50, 75, 100, total])
    fig.text(.045, .04, "Retrospective batch ranking. The review limits are hypothetical. A flagged transaction still needs investigation.",
             fontsize=10, color=GREY)
    finish(fig, "review_capacity.png")

    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for (model, s), c in zip(scores.items(), [GREY, TEAL, RUST, "#66589f"]):
        p, r, _ = precision_recall_curve(labels, s)
        ap = info["test"][model]["average_precision"]
        ax.step(r, p, where="post", color=c, lw=1.6, label=f"{model}  (AP {ap:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.04))
    ax.set_title("Precision and recall on the final 12 hours", loc="left", weight="bold", pad=12)
    ax.legend(loc="lower left", frameon=False)
    finish(fig, "precision_recall.png")


def explain(bundle, train, test, scores):
    import shap

    pipe = bundle["pipeline"]
    model = pipe.named_steps["model"]
    features = pipe.named_steps["features"]
    sample = test[INPUTS].sample(min(1000, len(test)), random_state=42)
    frame = features.transform(sample)
    if "scaler" in pipe.named_steps:
        scale = pipe.named_steps["scaler"]
        background = features.transform(train[INPUTS].sample(1000, random_state=42))
        explainer = shap.LinearExplainer(model, shap.maskers.Independent(
            scale.transform(background), max_samples=len(background)))
        x = scale.transform(frame)
        values = explainer(x).values
        np.testing.assert_allclose(values.sum(axis=1) + explainer.expected_value,
                                   model.decision_function(x), atol=1e-6)
        units = "absolute contribution to the logit"
    else:
        values = shap.TreeExplainer(model)(frame).values
        if values.ndim == 3:
            values = values[:, :, 1]
        units = "absolute contribution to model output"
    imp = pd.Series(np.abs(values).mean(axis=0), index=frame.columns).nlargest(10).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.barh(imp.index, imp, color=TEAL, height=.65)
    ax.set_title(f"{bundle['name']}  /  SHAP on {len(frame):,} test rows", loc="left", weight="bold", pad=12)
    ax.set_xlabel("Mean " + units)
    finish(fig, "shap.png")

    # Aggregate errors only. No raw transactions are written to the public report.
    flagged = np.zeros(len(test), dtype=bool)
    flagged[ranking(scores)[:capacity(len(test), PRIMARY)]] = True
    actual = test.Class.to_numpy().astype(bool)
    groups = np.select([flagged & actual, flagged, actual],
                       ["Caught fraud", "False alert", "Missed fraud"], default="True negative")
    errors = test.assign(outcome=groups).groupby("outcome").Amount.agg(["size", "median", "sum"])
    errors.round(2).to_csv(REPORTS / "error_analysis.csv")


def run():
    FIG.mkdir(parents=True, exist_ok=True)
    info = json.loads((REPORTS / "all_metrics.json").read_text())
    parts = time_split(load_data())
    test = parts["test"]
    bundle = joblib.load(LOCAL / "selected.joblib")  # only use local artifacts you generated
    with np.load(LOCAL / "scores.npz") as archive:
        scores = dict(archive)
    chosen = scores[info["selected"]]
    np.testing.assert_allclose(bundle["pipeline"].predict_proba(test[INPUTS])[:, 1], chosen)
    comparison = []
    for model, s in scores.items():
        metric = evaluate(test.Class, s)
        if metric != info["test"][model]:
            raise ValueError("Mismatched artifacts. Rerun the experiment.")
        comparison.append(dict(model=model, roc_auc=metric["roc_auc"],
                               average_precision=metric["average_precision"],
                               **metric["budgets"][str(PRIMARY)]))
    pd.DataFrame(comparison).to_csv(REPORTS / "model_comparison.csv", index=False)
    overview(info, scores, test.Class)
    explain(bundle, parts["train"], test, chosen)
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf8")
    (REPORTS / "dashboard.html").write_text(
        template.replace("__RESULTS__", json.dumps(info)), encoding="utf8")


if __name__ == "__main__":
    run()
