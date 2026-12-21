"""Row-local transformations. Fitted transforms live in the model pipeline."""
import numpy as np

from src.data_loader import PCA


def create_amount_features(df):
    out = df.copy()
    out["Amount_log"] = np.log1p(out.Amount)
    return out


def create_time_features(df):
    # Time is elapsed seconds, not local clock time.
    out = df.copy()
    phase = 2 * np.pi * (out.Time % 86400) / 86400
    out["Phase_sin"] = np.sin(phase)
    out["Phase_cos"] = np.cos(phase)
    return out


def create_interaction_features(df):
    out = df.copy()
    out["V14_x_V12"] = out.V14 * out.V12
    out["V14_x_V10"] = out.V14 * out.V10
    out["V17_x_V14"] = out.V17 * out.V14
    out["V_magnitude"] = np.sqrt((out[["V14", "V12", "V10", "V17"]] ** 2).sum(axis=1))
    return out


def run_feature_engineering(df):
    # Explicit input list prevents accidental training on labels or row numbers.
    out = df[[*PCA, "Time", "Amount"]]
    out = create_time_features(create_amount_features(out))
    return create_interaction_features(out).drop(columns="Time")
