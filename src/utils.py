"""Small formatting and JSON helpers."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np


def save_metrics(metrics, filepath):
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(convert_numpy_types(metrics), indent=2, allow_nan=False) + "\n",
                    encoding="utf8")


def convert_numpy_types(obj):
    """
    Recursively convert numpy types to Python native types for JSON serialization.

    Args:
        obj: Object to convert (dict, list, numpy type, etc.)

    Returns:
        Object with numpy types converted
    """
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    else:
        return obj


def format_number(n: float, decimals: int = 2) -> str:
    """
    Format a number with commas and decimal places.

    Args:
        n: Number to format
        decimals: Decimal places

    Returns:
        Formatted string
    """
    if abs(n) >= 1000:
        return f"{n:,.{decimals}f}"
    return f"{n:.{decimals}f}"


def get_timestamp() -> str:
    """
    Get current timestamp as a formatted string.

    Returns:
        Timestamp string (YYYY-MM-DD_HH-MM-SS)
    """
    return datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
