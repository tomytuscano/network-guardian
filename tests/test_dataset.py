"""Tests for dataset generation module."""

import pandas as pd
import pytest
import numpy as np

from src.dataset_generator import validate_data, balance_classes


class TestValidateData:
    """Tests for data validation."""

    def test_replaces_infinity(self):
        """Should replace inf values with NaN then 0."""
        df = pd.DataFrame({
            'a': [1.0, np.inf, 3.0],
            'b': [4.0, 5.0, -np.inf],
            'label': [0, 1, 2]
        })

        result = validate_data(df)

        assert not np.isinf(result['a']).any()
        assert not np.isinf(result['b']).any()
        assert result['a'].iloc[1] == 0.0
        assert result['b'].iloc[2] == 0.0

    def test_fills_nan(self):
        """Should fill NaN values with 0."""
        df = pd.DataFrame({
            'a': [1.0, np.nan, 3.0],
            'b': [np.nan, 5.0, 6.0],
            'label': [0, 1, 2]
        })

        result = validate_data(df)

        assert not result['a'].isna().any()
        assert not result['b'].isna().any()

    def test_removes_duplicates(self):
        """Should remove duplicate rows."""
        df = pd.DataFrame({
            'a': [1.0, 1.0, 2.0],
            'b': [3.0, 3.0, 4.0],
            'label': [0, 0, 1]
        })

        result = validate_data(df)

        assert len(result) == 2

    def test_drops_high_nan_columns(self):
        """Should drop columns with >50% NaN."""
        df = pd.DataFrame({
            'a': [1.0, 2.0, 3.0, 4.0],
            'b': [np.nan, np.nan, np.nan, 1.0],  # 75% NaN
            'label': [0, 1, 2, 3]
        })

        result = validate_data(df)

        assert 'a' in result.columns
        assert 'b' not in result.columns


class TestBalanceClasses:
    """Tests for class balancing."""

    def test_undersample(self):
        """Undersample should reduce all classes to minority size."""
        df = pd.DataFrame({
            'feature': [1.0] * 100 + [2.0] * 50 + [3.0] * 25,
            'label': [0] * 100 + [1] * 50 + [2] * 25
        })

        result = balance_classes(df, method='undersample')

        # All classes should have 25 samples (minority size)
        assert len(result[result['label'] == 0]) == 25
        assert len(result[result['label'] == 1]) == 25
        assert len(result[result['label'] == 2]) == 25

    def test_oversample(self):
        """Oversample should increase all classes to majority size."""
        df = pd.DataFrame({
            'feature': [1.0] * 100 + [2.0] * 50 + [3.0] * 25,
            'label': [0] * 100 + [1] * 50 + [2] * 25
        })

        result = balance_classes(df, method='oversample')

        # All classes should have 100 samples (majority size)
        assert len(result[result['label'] == 0]) == 100
        assert len(result[result['label'] == 1]) == 100
        assert len(result[result['label'] == 2]) == 100

    def test_preserves_features(self):
        """Balancing should preserve feature columns."""
        df = pd.DataFrame({
            'feature_a': [1.0, 2.0, 3.0, 4.0],
            'feature_b': [5.0, 6.0, 7.0, 8.0],
            'label': [0, 0, 1, 1]
        })

        result = balance_classes(df, method='undersample')

        assert 'feature_a' in result.columns
        assert 'feature_b' in result.columns
        assert 'label' in result.columns

    def test_shuffles_result(self):
        """Result should be shuffled."""
        df = pd.DataFrame({
            'feature': list(range(100)),
            'label': [0] * 50 + [1] * 50
        })

        result = balance_classes(df, method='undersample')

        # After shuffling, labels shouldn't be in order
        # (This is probabilistic but extremely unlikely to fail)
        labels = result['label'].tolist()
        assert labels != sorted(labels)
