"""
Unit Tests for Utility Functions
================================
"""

import pytest
import numpy as np
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    convert_numpy_types,
    format_number,
    get_timestamp,
    save_metrics,
)


class TestConvertNumpyTypes:
    """Tests for numpy type conversion utility."""
    
    def test_int_conversion(self):
        assert convert_numpy_types(np.int64(42)) == 42
        assert isinstance(convert_numpy_types(np.int64(42)), int)
    
    def test_float_conversion(self):
        assert convert_numpy_types(np.float64(3.14)) == 3.14
        assert isinstance(convert_numpy_types(np.float64(3.14)), float)
    
    def test_array_conversion(self):
        arr = np.array([1, 2, 3])
        result = convert_numpy_types(arr)
        assert result == [1, 2, 3]
        assert isinstance(result, list)
    
    def test_bool_conversion(self):
        assert convert_numpy_types(np.bool_(True)) is True
        assert isinstance(convert_numpy_types(np.bool_(True)), bool)
    
    def test_nested_dict(self):
        data = {
            'score': np.float64(0.95),
            'count': np.int32(100),
            'values': np.array([1.0, 2.0]),
        }
        result = convert_numpy_types(data)
        assert result == {'score': 0.95, 'count': 100, 'values': [1.0, 2.0]}
        # Should be JSON-serializable
        json.dumps(result)
    
    def test_plain_python_types_unchanged(self):
        assert convert_numpy_types(42) == 42
        assert convert_numpy_types('hello') == 'hello'
        assert convert_numpy_types(None) is None


class TestFormatNumber:
    """Tests for number formatting utility."""
    
    def test_small_number(self):
        assert format_number(3.14) == '3.14'
    
    def test_large_number_with_commas(self):
        assert format_number(1234567.89) == '1,234,567.89'
    
    def test_custom_decimals(self):
        assert format_number(3.14159, decimals=4) == '3.1416'
    
    def test_zero(self):
        assert format_number(0) == '0.00'


class TestGetTimestamp:
    """Tests for timestamp generation."""
    
    def test_format(self):
        ts = get_timestamp()
        # Should match YYYY-MM-DD_HH-MM-SS pattern
        parts = ts.split('_')
        assert len(parts) == 2
        assert len(parts[0].split('-')) == 3  # date part
        assert len(parts[1].split('-')) == 3  # time part


class TestSaveMetrics:
    """Tests for metric saving."""
    
    def test_save_and_load(self, tmp_path):
        metrics = {'accuracy': 0.95, 'f1': 0.88}
        filepath = os.path.join(str(tmp_path), 'metrics.json')
        save_metrics(metrics, filepath)
        
        with open(filepath, 'r') as f:
            loaded = json.load(f)
        
        assert loaded == metrics
