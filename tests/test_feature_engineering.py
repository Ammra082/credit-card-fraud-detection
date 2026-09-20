"""
Unit Tests for Feature Engineering Module
=========================================
Tests for feature creation functions to ensure
correctness and edge case handling.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_engineering import (
    scale_amount,
    create_time_features,
    create_amount_features,
    create_interaction_features,
    run_feature_engineering,
)


@pytest.fixture
def sample_transaction_df():
    """Create a minimal sample transaction DataFrame for testing."""
    np.random.seed(42)
    n = 100
    data = {
        'Time': np.random.uniform(0, 172800, n),  # 2 days in seconds
        'Amount': np.random.exponential(50, n),
        'Class': np.concatenate([np.zeros(95), np.ones(5)]).astype(int),
    }
    # Add PCA features V1-V28
    for i in range(1, 29):
        data[f'V{i}'] = np.random.randn(n)
    
    return pd.DataFrame(data)


class TestScaleAmount:
    """Tests for the scale_amount function."""
    
    def test_robust_scaler_output_shape(self, sample_transaction_df):
        df_scaled, scaler = scale_amount(sample_transaction_df, method='robust')
        assert 'Amount_scaled' in df_scaled.columns
        assert len(df_scaled) == len(sample_transaction_df)
    
    def test_standard_scaler_output_shape(self, sample_transaction_df):
        df_scaled, scaler = scale_amount(sample_transaction_df, method='standard')
        assert 'Amount_scaled' in df_scaled.columns
    
    def test_standard_scaler_zero_mean(self, sample_transaction_df):
        df_scaled, _ = scale_amount(sample_transaction_df, method='standard')
        assert abs(df_scaled['Amount_scaled'].mean()) < 0.01  # approximately zero mean
    
    def test_original_amount_preserved(self, sample_transaction_df):
        df_scaled, _ = scale_amount(sample_transaction_df)
        assert 'Amount' in df_scaled.columns  # original column still exists
        pd.testing.assert_series_equal(df_scaled['Amount'], sample_transaction_df['Amount'])


class TestTimeFeatures:
    """Tests for the create_time_features function."""
    
    def test_hour_range(self, sample_transaction_df):
        df_feat = create_time_features(sample_transaction_df)
        assert df_feat['Hour'].min() >= 0
        assert df_feat['Hour'].max() <= 23
    
    def test_is_night_binary(self, sample_transaction_df):
        df_feat = create_time_features(sample_transaction_df)
        assert set(df_feat['Is_Night'].unique()).issubset({0, 1})
    
    def test_night_hours_correct(self):
        """Verify that hours 22-23 and 0-5 are flagged as night."""
        df = pd.DataFrame({
            'Time': [0, 3600*3, 3600*12, 3600*22, 3600*23],  # hours 0, 3, 12, 22, 23
            'Amount': [100]*5, 'Class': [0]*5,
        })
        for i in range(1, 29):
            df[f'V{i}'] = 0.0
        
        df_feat = create_time_features(df)
        expected = [1, 1, 0, 1, 1]  # 0,3=night; 12=day; 22,23=night
        assert df_feat['Is_Night'].tolist() == expected
    
    def test_cyclical_encoding_range(self, sample_transaction_df):
        df_feat = create_time_features(sample_transaction_df)
        assert df_feat['Hour_sin'].min() >= -1.0
        assert df_feat['Hour_sin'].max() <= 1.0
        assert df_feat['Hour_cos'].min() >= -1.0
        assert df_feat['Hour_cos'].max() <= 1.0


class TestAmountFeatures:
    """Tests for the create_amount_features function."""
    
    def test_log_amount_positive(self, sample_transaction_df):
        df_feat = create_amount_features(sample_transaction_df)
        assert (df_feat['Amount_log'] >= 0).all()
    
    def test_small_amount_detection(self):
        df = pd.DataFrame({
            'Time': [0, 1, 2], 'Amount': [0.50, 1.00, 100.00], 'Class': [0, 0, 0],
        })
        for i in range(1, 29):
            df[f'V{i}'] = 0.0
        
        df_feat = create_amount_features(df)
        assert df_feat['Is_Small_Amount'].tolist() == [1, 0, 0]
    
    def test_round_amount_detection(self):
        df = pd.DataFrame({
            'Time': [0, 1, 2], 'Amount': [100.00, 99.99, 50.00], 'Class': [0, 0, 0],
        })
        for i in range(1, 29):
            df[f'V{i}'] = 0.0
        
        df_feat = create_amount_features(df)
        assert df_feat['Is_Round_Amount'].tolist() == [1, 0, 1]


class TestInteractionFeatures:
    """Tests for the create_interaction_features function."""
    
    def test_interaction_columns_created(self, sample_transaction_df):
        df_feat = create_interaction_features(sample_transaction_df)
        expected_cols = ['V14_x_V12', 'V14_x_V10', 'V17_x_V14', 'V_magnitude']
        for col in expected_cols:
            assert col in df_feat.columns
    
    def test_magnitude_non_negative(self, sample_transaction_df):
        df_feat = create_interaction_features(sample_transaction_df)
        assert (df_feat['V_magnitude'] >= 0).all()


class TestFullPipeline:
    """Tests for the complete feature engineering pipeline."""
    
    def test_pipeline_runs_without_error(self, sample_transaction_df):
        df_feat = run_feature_engineering(sample_transaction_df)
        assert len(df_feat) == len(sample_transaction_df)
    
    def test_pipeline_drops_original_columns(self, sample_transaction_df):
        df_feat = run_feature_engineering(sample_transaction_df, drop_original=True)
        assert 'Time' not in df_feat.columns
        assert 'Amount' not in df_feat.columns
    
    def test_pipeline_keeps_original_columns(self, sample_transaction_df):
        df_feat = run_feature_engineering(sample_transaction_df, drop_original=False)
        assert 'Time' in df_feat.columns
        assert 'Amount' in df_feat.columns
