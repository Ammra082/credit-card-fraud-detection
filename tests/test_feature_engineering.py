"""Tests for the input contract, transformations and training boundary."""
import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_loader import INPUTS, time_split, validate
from src.feature_engineering import run_feature_engineering
from src.model_training import candidate_models


@pytest.fixture
def rows():
    frame = pd.DataFrame(np.random.default_rng(1).normal(size=(200, len(INPUTS))), columns=INPUTS)
    frame["Time"] = np.arange(200) * 864
    frame["Amount"] = np.arange(200)
    frame["Class"] = (np.arange(200) % 20 == 0).astype(int)
    return frame


@pytest.mark.parametrize("col,value", [("Time", -1), ("Amount", -1), ("Class", 2),
                                       ("V1", np.inf), ("Class", np.nan), ("Amount", np.nan)])
def test_reject_bad_input(rows, col, value):
    rows.loc[0, col] = value
    with pytest.raises(ValueError):
        validate(rows)


def test_missing_column(rows):
    with pytest.raises(ValueError):
        validate(rows.drop(columns="V4"))


def test_no_boundary_overlap(rows):
    validate(rows)
    parts = time_split(rows)
    assert [len(d) for d in parts.values()] == [100, 50, 50]
    assert parts["validation"].Time.min() == 86400
    assert parts["test"].Time.min() == 129600
    pd.testing.assert_frame_equal(pd.concat(parts.values()), rows)


def test_empty_test_window(rows):
    with pytest.raises(ValueError):
        time_split(rows[:150])


def test_features_are_row_local(rows):
    full = run_feature_engineering(rows)
    pd.testing.assert_frame_equal(full.iloc[:10], run_feature_engineering(rows.iloc[:10]))
    assert not {"Time", "Class", "Is_Night"}.intersection(full)
    assert full.shape == (200, 36)
    assert full.Amount_log.iat[0] == 0
    assert (full.V_magnitude >= 0).all()
    assert np.allclose(full.V14_x_V12, rows.V14 * rows.V12)
    assert np.allclose(full.Phase_sin ** 2 + full.Phase_cos ** 2, 1)


@pytest.mark.parametrize("name", ["Logistic", "Logistic + SMOTE", "Random forest", "XGBoost"])
def test_pipeline_round_trip(rows, tmp_path, name):
    train = rows.iloc[:160]
    test = rows.iloc[160:][INPUTS].copy()
    test["Amount"] = 1e6
    pipe = dict(candidate_models(train.Class))[name]
    if name in ("Random forest", "XGBoost"):
        pipe.set_params(model__n_jobs=1, model__n_estimators=3)
    pipe.fit(train[INPUTS], train.Class)
    scores = pipe.predict_proba(test)
    assert scores.shape == (40, 2)
    if "scaler" in pipe.named_steps:
        scaler = pipe.named_steps["scaler"]
        assert scaler.n_samples_seen_ == len(train)
        assert scaler.mean_[28] == train.Amount.mean()
    if name == "Logistic + SMOTE":
        assert pipe.named_steps["oversample"].sampling_strategy_[1] > 0
    joblib.dump(pipe, tmp_path / "pipeline.joblib")
    restored = joblib.load(tmp_path / "pipeline.joblib")
    assert np.allclose(restored.predict_proba(test), scores)
