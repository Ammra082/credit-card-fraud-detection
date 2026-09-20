"""
Utility Functions
=================
Helper functions used across the pipeline.
"""

import os
import json
import pickle
import logging
import numpy as np
import pandas as pd
from datetime import datetime

logger = logging.getLogger(__name__)


def save_model(model, model_name: str, output_dir: str = 'reports') -> str:
    """
    Save a trained model to disk.
    
    Args:
        model: Trained model object
        model_name: Name for the saved file
        output_dir: Directory to save to
    
    Returns:
        Path to saved model
    """
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{model_name.lower().replace(' ', '_')}_model.pkl"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    logger.info(f"Saved model to {filepath}")
    return filepath


def load_model(filepath: str):
    """
    Load a trained model from disk.
    
    Args:
        filepath: Path to the pickle file
    
    Returns:
        Loaded model object
    """
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    
    logger.info(f"Loaded model from {filepath}")
    return model


def save_metrics(metrics: dict, filepath: str) -> None:
    """
    Save evaluation metrics to a JSON file.
    
    Args:
        metrics: Dictionary of metrics
        filepath: Output JSON file path
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Convert numpy types to Python native types
    clean_metrics = convert_numpy_types(metrics)
    
    with open(filepath, 'w') as f:
        json.dump(clean_metrics, f, indent=2)
    
    logger.info(f"Saved metrics to {filepath}")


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


def print_section_header(title: str, char: str = '=', width: int = 60) -> None:
    """
    Print a formatted section header for console output.
    
    Args:
        title: Section title
        char: Character to use for the border
        width: Width of the border
    """
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")
