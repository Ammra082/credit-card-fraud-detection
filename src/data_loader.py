"""
Data Loading & Preparation Module
=================================
Handles loading the credit card fraud dataset, initial cleaning,
and train/test splitting.
"""

import os
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Path constants
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
DEFAULT_DATA_PATH = os.path.join(DATA_DIR, 'creditcard.csv')


def load_data(filepath: str = None) -> pd.DataFrame:
    """
    Load the credit card transaction dataset.
    
    Args:
        filepath: Path to the CSV file. Defaults to data/creditcard.csv
    
    Returns:
        pd.DataFrame with transaction data
    """
    filepath = filepath or DEFAULT_DATA_PATH
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}.\n"
            "Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "Place 'creditcard.csv' in the data/ folder."
        )
    
    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df):,} transactions with {df.shape[1]} columns")
    
    return df


def inspect_data(df: pd.DataFrame) -> dict:
    """
    Generate a summary report of the dataset.
    
    Args:
        df: Transaction DataFrame
    
    Returns:
        Dictionary with dataset statistics
    """
    fraud_count = df['Class'].sum()
    total_count = len(df)
    
    summary = {
        'total_transactions': total_count,
        'fraud_transactions': int(fraud_count),
        'legitimate_transactions': int(total_count - fraud_count),
        'fraud_percentage': round(100 * fraud_count / total_count, 4),
        'columns': list(df.columns),
        'missing_values': int(df.isnull().sum().sum()),
        'duplicate_rows': int(df.duplicated().sum()),
        'amount_stats': {
            'mean': round(df['Amount'].mean(), 2),
            'median': round(df['Amount'].median(), 2),
            'std': round(df['Amount'].std(), 2),
            'min': round(df['Amount'].min(), 2),
            'max': round(df['Amount'].max(), 2),
        },
        'time_range_hours': round(df['Time'].max() / 3600, 2),
    }
    
    logger.info(f"Dataset: {total_count:,} transactions | "
                f"Fraud: {fraud_count:,} ({summary['fraud_percentage']}%) | "
                f"Missing: {summary['missing_values']}")
    
    return summary


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset: handle missing values, duplicates, and data types.
    
    Args:
        df: Raw transaction DataFrame
    
    Returns:
        Cleaned DataFrame
    """
    logger.info("Cleaning data...")
    df_clean = df.copy()
    
    # Drop exact duplicate rows
    n_duplicates = df_clean.duplicated().sum()
    if n_duplicates > 0:
        df_clean = df_clean.drop_duplicates()
        logger.info(f"Removed {n_duplicates} duplicate rows")
    
    # Handle missing values (dataset is typically clean, but good practice)
    if df_clean.isnull().sum().sum() > 0:
        # For numerical features, fill with median
        df_clean = df_clean.fillna(df_clean.median(numeric_only=True))
        logger.info("Filled missing values with column medians")
    
    # Ensure correct data types
    df_clean['Class'] = df_clean['Class'].astype(int)
    
    logger.info(f"Clean dataset: {len(df_clean):,} transactions")
    return df_clean


def split_data(
    df: pd.DataFrame,
    target_col: str = 'Class',
    test_size: float = 0.2,
    random_state: int = 42
) -> tuple:
    """
    Split data into train and test sets with stratification.
    
    Args:
        df: Cleaned DataFrame
        target_col: Name of the target column
        test_size: Proportion for test set
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Maintain fraud ratio in both sets
    )
    
    logger.info(
        f"Train set: {len(X_train):,} samples "
        f"(fraud: {y_train.sum():,}, {100*y_train.mean():.3f}%)"
    )
    logger.info(
        f"Test set:  {len(X_test):,} samples "
        f"(fraud: {y_test.sum():,}, {100*y_test.mean():.3f}%)"
    )
    
    return X_train, X_test, y_train, y_test
