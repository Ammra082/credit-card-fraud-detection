"""Input contract and chronological holdouts for the ULB dataset."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "creditcard.csv"
PCA = [f"V{i}" for i in range(1, 29)]
INPUTS = ["Time", *PCA, "Amount"]


def validate(df):
    required = INPUTS + ["Class"]
    missing = set(required) - set(df.columns)
    if missing or df.empty:
        raise ValueError(f"Empty input or missing columns: {sorted(missing)}")
    if not np.isfinite(df[required].to_numpy(dtype=float)).all():
        raise ValueError("Expected finite numeric values. Inspect nulls before fitting.")
    if not df.Class.isin([0, 1]).all() or (df[["Time", "Amount"]] < 0).any().any():
        raise ValueError("Expected binary labels and nonnegative time and amount.")


def load_data(filepath=DEFAULT_DATA_PATH):
    df = pd.read_csv(filepath)
    validate(df)
    # Keep the original row order for ties. No unique card or purchase ID is supplied.
    return df[INPUTS + ["Class"]].sort_values("Time", kind="stable").reset_index(drop=True)


def time_split(df):
    hour = df.Time / 3600
    parts = {"train": df[hour < 24], "validation": df[(hour >= 24) & (hour < 36)],
             "test": df[hour >= 36]}
    for name, part in parts.items():
        if part.Class.nunique() != 2:
            raise ValueError(f"{name} needs examples of both classes")
    return parts
