"""
Feature Engineering Module
==========================
Create meaningful features from raw transaction data to improve
fraud detection model performance.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
import logging

logger = logging.getLogger(__name__)


def scale_amount(df: pd.DataFrame, method: str = 'robust') -> pd.DataFrame:
    """
    Scale the 'Amount' column which is not PCA-transformed like V1-V28.
    
    Args:
        df: DataFrame with 'Amount' column
        method: 'standard' for StandardScaler, 'robust' for RobustScaler
    
    Returns:
        DataFrame with scaled amount
    """
    df_scaled = df.copy()
    
    if method == 'robust':
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()
    
    df_scaled['Amount_scaled'] = scaler.fit_transform(
        df_scaled[['Amount']]
    )
    
    logger.info(f"Scaled 'Amount' using {method} scaler")
    return df_scaled, scaler


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer time-based features from the 'Time' column.
    
    Args:
        df: DataFrame with 'Time' column (seconds from first transaction)
    
    Returns:
        DataFrame with new time features
    """
    df_feat = df.copy()
    
    # Hour of day (Time is in seconds, wraps every 24 hours)
    df_feat['Hour'] = (df_feat['Time'] / 3600).astype(int) % 24
    
    # Is it during night hours (higher fraud risk)?
    df_feat['Is_Night'] = df_feat['Hour'].apply(
        lambda h: 1 if (h >= 22 or h <= 5) else 0
    )
    
    # Day number (which day of the 2-day dataset)
    df_feat['Day'] = (df_feat['Time'] / 86400).astype(int)
    
    # Sine/cosine encoding of hour (captures cyclical nature)
    df_feat['Hour_sin'] = np.sin(2 * np.pi * df_feat['Hour'] / 24)
    df_feat['Hour_cos'] = np.cos(2 * np.pi * df_feat['Hour'] / 24)
    
    logger.info("Created time-based features: Hour, Is_Night, Day, Hour_sin, Hour_cos")
    return df_feat


def create_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer amount-based features.
    
    Args:
        df: DataFrame with 'Amount' column
    
    Returns:
        DataFrame with new amount features
    """
    df_feat = df.copy()
    
    # Log-transform of amount (handles skewness)
    df_feat['Amount_log'] = np.log1p(df_feat['Amount'])
    
    # Amount bins
    df_feat['Amount_bin'] = pd.cut(
        df_feat['Amount'],
        bins=[0, 10, 50, 100, 500, 1000, float('inf')],
        labels=[0, 1, 2, 3, 4, 5],
        include_lowest=True,
    ).astype(float)
    
    # Is it a round number? (common in fraud)
    df_feat['Is_Round_Amount'] = (
        df_feat['Amount'] == df_feat['Amount'].round(0)
    ).astype(int)
    
    # Is it a very small amount? (testing stolen cards)
    df_feat['Is_Small_Amount'] = (df_feat['Amount'] < 1.0).astype(int)
    
    logger.info("Created amount features: Amount_log, Amount_bin, Is_Round_Amount, Is_Small_Amount")
    return df_feat


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interaction features between key PCA components.
    
    Args:
        df: DataFrame with V1-V28 columns
    
    Returns:
        DataFrame with interaction features
    """
    df_feat = df.copy()
    
    # Key PCA components known to be important for fraud detection
    # V14, V12, V10 are typically most discriminative
    df_feat['V14_x_V12'] = df_feat['V14'] * df_feat['V12']
    df_feat['V14_x_V10'] = df_feat['V14'] * df_feat['V10']
    df_feat['V17_x_V14'] = df_feat['V17'] * df_feat['V14']
    
    # Magnitude of key components
    df_feat['V_magnitude'] = np.sqrt(
        df_feat['V14']**2 + df_feat['V12']**2 + df_feat['V10']**2 + df_feat['V17']**2
    )
    
    logger.info("Created interaction features: V14_x_V12, V14_x_V10, V17_x_V14, V_magnitude")
    return df_feat


def run_feature_engineering(df: pd.DataFrame, drop_original: bool = True) -> pd.DataFrame:
    """
    Run the complete feature engineering pipeline.
    
    Args:
        df: Cleaned DataFrame
        drop_original: Whether to drop original Time and Amount columns
    
    Returns:
        DataFrame with all engineered features
    """
    logger.info("=" * 50)
    logger.info("Running feature engineering pipeline...")
    
    # Apply all feature transformations
    df_feat = create_time_features(df)
    df_feat = create_amount_features(df_feat)
    df_feat = create_interaction_features(df_feat)
    df_feat, scaler = scale_amount(df_feat)
    
    # Drop original unscaled columns
    if drop_original:
        df_feat = df_feat.drop(columns=['Time', 'Amount'], errors='ignore')
        logger.info("Dropped original 'Time' and 'Amount' columns")
    
    logger.info(f"Feature engineering complete. Shape: {df_feat.shape}")
    logger.info("=" * 50)
    
    return df_feat


def get_feature_names(include_pca: bool = True) -> list:
    """
    Get the list of all feature names after engineering.
    
    Args:
        include_pca: Whether to include V1-V28 PCA features
    
    Returns:
        List of feature names
    """
    features = []
    
    if include_pca:
        features += [f'V{i}' for i in range(1, 29)]
    
    features += [
        'Hour', 'Is_Night', 'Day', 'Hour_sin', 'Hour_cos',
        'Amount_log', 'Amount_bin', 'Is_Round_Amount', 'Is_Small_Amount',
        'V14_x_V12', 'V14_x_V10', 'V17_x_V14', 'V_magnitude',
        'Amount_scaled'
    ]
    
    return features
