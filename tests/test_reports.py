"""Check that the checked-in portfolio agrees with the underlying results."""
import csv
import json
from pathlib import Path

from src.evaluation import PRIMARY, capacity, choose

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def test_published_results():
    data = json.loads((REPORTS / "all_metrics.json").read_text())
    assert data["selected"] == choose(data["validation"])
    for split in ("validation", "test"):
        info = data["splits"][split]
        for result in data[split].values():
            previous = 0
            for scale, metrics in sorted(result["budgets"].items(), key=lambda item: int(item[0])):
                assert metrics["reviews"] == capacity(info["rows"], int(scale))
                assert metrics["caught"] + metrics["false_alerts"] == metrics["reviews"]
                assert metrics["caught"] + metrics["missed"] == info["fraud"]
                assert metrics["true_negatives"] + metrics["missed"] + metrics["reviews"] == info["rows"]
                assert previous <= metrics["caught"]
                previous = metrics["caught"]
    with (REPORTS / "model_comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert set(r["model"] for r in rows) == set(data["test"])
    for row in rows:
        target = data["test"][row["model"]]["budgets"][str(PRIMARY)]
        for field in ("caught", "false_alerts", "missed", "reviews"):
            assert int(row[field]) == target[field]


def test_dashboard_matches_results():
    metrics = json.loads((REPORTS / "all_metrics.json").read_text())
    template = (REPORTS.parent / "src/dashboard.html").read_text(encoding="utf8")
    report = (REPORTS / "dashboard.html").read_text(encoding="utf8")
    assert report == template.replace("__RESULTS__", json.dumps(metrics))
