"""Run from the project root with python -m src.experiment."""
import hashlib

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from src.data_loader import DEFAULT_DATA_PATH, INPUTS, ROOT, load_data, time_split
from src.evaluation import choose, counts, evaluate, validation_cutoff
from src.model_training import candidate_models
from src.utils import save_metrics

REPORTS = ROOT / "reports"
LOCAL = ROOT / "artifacts"


def run():
    REPORTS.mkdir(exist_ok=True)
    LOCAL.mkdir(exist_ok=True)
    data = load_data()
    parts = time_split(data)
    audit = {s: dict(rows=len(d), fraud=int(d.Class.sum()), duplicates=int(d.duplicated().sum()))
             for s, d in parts.items()}
    print(audit, flush=True)
    train, val, test = (parts[s] for s in ("train", "validation", "test"))
    models, validation, cutoffs = {}, {}, {}
    for name, model in candidate_models(train.Class):
        print("Training", name, flush=True)
        model.fit(train[INPUTS], train.Class)
        models[name] = model
        scores = model.predict_proba(val[INPUTS])[:, 1]
        validation[name] = evaluate(val.Class, scores)
        cutoffs[name] = validation_cutoff(scores)

    winner = choose(validation)
    print("Validation selection:", winner, flush=True)
    threshold = cutoffs[winner]
    joblib.dump(dict(pipeline=models[winner], name=winner, threshold=threshold),
                LOCAL / "selected.joblib", compress=3)

    # Freeze policy first. All test comparisons below are descriptive.
    predictions = {n: m.predict_proba(test[INPUTS])[:, 1] for n, m in models.items()}
    np.savez_compressed(LOCAL / "scores.npz", **predictions)
    results = {n: evaluate(test.Class, s) for n, s in predictions.items()}
    fixed = counts(test.Class, np.flatnonzero(predictions[winner] >= threshold))
    unique = ~test.duplicated()
    sensitivity = evaluate(test.Class[unique], predictions[winner][unique])
    digest = hashlib.sha256()
    with DEFAULT_DATA_PATH.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    record = dict(input_sha256=digest.hexdigest(),
                  splits=audit, validation=validation, selected=winner, test=results,
                  validation_threshold=threshold, fixed_threshold_test=fixed,
                  deduplicated_test=sensitivity)
    save_metrics(record, REPORTS / "all_metrics.json")
    print("Test at 50 per 10,000:", results[winner]["budgets"]["50"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        run()
