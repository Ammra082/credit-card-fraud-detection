import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from src.evaluation import capacity, choose, counts, evaluate, ranking, validation_cutoff
from src.sql_analysis import build_db


def test_counts_and_capacity():
    assert capacity(92576, 50) == 462
    assert counts([1, 0, 1, 0], [0, 1]) == dict(
        reviews=2, caught=1, missed=1, false_alerts=1, true_negatives=1, precision=.5, recall=.5)
    assert counts([0, 1], [])["missed"] == 1


def test_ties_and_cutoff():
    scores = np.r_[.8, .8, np.zeros(198)]
    assert ranking(scores)[0] == 0
    assert validation_cutoff(scores) == .8
    assert sum(scores >= validation_cutoff(scores)) == 2
    assert capacity(len(scores), 50) == 1


@pytest.mark.parametrize("budget", [-1, 10001])
def test_impossible_budget(budget):
    with pytest.raises(ValueError):
        capacity(50, budget)


def test_invalid_scores():
    with pytest.raises(ValueError):
        ranking([1, np.nan])
    with pytest.raises(ValueError):
        evaluate([0, 1], [0])


def test_selection_uses_validation_budget_then_ap():
    val = {k: {"budgets": {"50": {"caught": tp}}, "average_precision": ap}
           for k, tp, ap in [("a", 4, .8), ("b", 5, .5), ("c", 5, .6)]}
    assert choose(val) == "c"


def test_sql_prior_only_and_time_ties():
    rows = pd.DataFrame({"Time": [0]*102 + [86400], "Amount": range(103), "Class": [0]*103})
    with closing(sqlite3.connect(":memory:")) as conn:
        build_db(conn, rows)
        history = conn.execute("SELECT * FROM prior_activity ORDER BY transaction_id").fetchall()
        assert history[0][3:6] == (0, None, None)
        assert history[1][-1] is None
        assert history[101][3:6] == (100, 50.5, 100)
        for view in ("hourly_summary", "amount_summary"):
            assert conn.execute(f"SELECT SUM(transactions) FROM {view}").fetchone()[0] == 102
