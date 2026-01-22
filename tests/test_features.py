"""Tests for feature extraction module."""

import math

import pytest

from src.features import (
    FeatureExtractor,
    calculate_entropy,
    calculate_payload_entropy_from_splt,
)


class TestCalculateEntropy:
    """Tests for Shannon entropy calculation."""

    def test_empty_data(self):
        """Empty data should return 0."""
        assert calculate_entropy(b"") == 0.0
        assert calculate_entropy([]) == 0.0

    def test_single_byte(self):
        """Single repeated byte has zero entropy."""
        assert calculate_entropy(b"\x00" * 100) == 0.0
        assert calculate_entropy(b"\xff" * 50) == 0.0

    def test_two_equal_bytes(self):
        """Two equally frequent bytes have entropy of 1."""
        data = b"\x00" * 50 + b"\xff" * 50
        entropy = calculate_entropy(data)
        assert abs(entropy - 1.0) < 0.01

    def test_max_entropy(self):
        """All 256 byte values equally distributed gives max entropy ~8."""
        data = bytes(range(256))
        entropy = calculate_entropy(data)
        assert abs(entropy - 8.0) < 0.01

    def test_list_input(self):
        """Should accept list of integers."""
        data = [0, 0, 0, 0, 255, 255, 255, 255]
        entropy = calculate_entropy(data)
        assert abs(entropy - 1.0) < 0.01

    def test_list_with_out_of_range(self):
        """Values outside 0-255 should be clamped."""
        data = [-10, 0, 256, 300, 128]
        # Should not raise
        entropy = calculate_entropy(data)
        assert entropy >= 0

    def test_none_values_filtered(self):
        """None values in list should be filtered."""
        data = [0, None, 255, None, 0, 255]
        entropy = calculate_entropy(data)
        assert abs(entropy - 1.0) < 0.01


class TestPayloadEntropyFromSPLT:
    """Tests for SPLT-based entropy calculation."""

    def test_empty_splt(self):
        """Empty or None SPLT returns 0."""
        assert calculate_payload_entropy_from_splt(None) == 0.0
        assert calculate_payload_entropy_from_splt([]) == 0.0

    def test_all_zeros_filtered(self):
        """Zero-size packets should be filtered."""
        assert calculate_payload_entropy_from_splt([0, 0, 0]) == 0.0

    def test_uniform_sizes(self):
        """Uniform packet sizes give low entropy."""
        entropy = calculate_payload_entropy_from_splt([100, 100, 100, 100])
        assert entropy == 0.0  # All same value

    def test_varied_sizes(self):
        """Varied packet sizes give higher entropy."""
        entropy = calculate_payload_entropy_from_splt([64, 128, 256, 512, 1024])
        assert entropy > 0

    def test_typical_traffic_pattern(self):
        """Typical web traffic pattern."""
        # Small requests, large responses
        splt = [64, 1460, 52, 1460, 52, 1460, 52, 64, 52, 52]
        entropy = calculate_payload_entropy_from_splt(splt)
        assert 0 < entropy < 8


class TestFeatureExtractor:
    """Tests for FeatureExtractor class."""

    def test_extract_from_flow(self, sample_flow):
        """Should extract numeric features from flow."""
        extractor = FeatureExtractor()
        features = extractor.extract_from_flow(sample_flow)

        assert isinstance(features, dict)
        assert len(features) > 0

        # Check some expected features
        assert 'bidirectional_packets' in features
        assert 'bidirectional_bytes' in features
        assert features['bidirectional_packets'] == 100.0

    def test_excludes_identifiers(self, sample_flow):
        """Should exclude IP addresses, MACs, ports."""
        extractor = FeatureExtractor()
        features = extractor.extract_from_flow(sample_flow)

        # These should NOT be in features
        assert 'src_ip' not in features
        assert 'dst_ip' not in features
        assert 'src_port' not in features
        assert 'dst_port' not in features
        assert 'src_mac' not in features
        assert 'dst_mac' not in features

    def test_engineered_features(self, sample_flow):
        """Should include engineered features."""
        extractor = FeatureExtractor()
        features = extractor.extract_from_flow(sample_flow)

        # Check engineered features
        assert 'payload_size_entropy' in features
        assert 'byte_ratio' in features
        assert 'packet_ratio' in features
        assert 'avg_packet_size' in features
        assert 'bytes_per_second' in features

    def test_byte_ratio_calculation(self, sample_flow):
        """Byte ratio should be correct."""
        extractor = FeatureExtractor()
        features = extractor.extract_from_flow(sample_flow)

        expected_ratio = 30000 / 50000  # src2dst / total
        assert abs(features['byte_ratio'] - expected_ratio) < 0.01

    def test_extract_feature_vector_requires_names(self, sample_flow):
        """extract_feature_vector should fail without feature_names."""
        extractor = FeatureExtractor()

        with pytest.raises(ValueError, match="feature_names must be set"):
            extractor.extract_feature_vector(sample_flow)

    def test_extract_feature_vector_order(self, sample_flow):
        """Feature vector should be in specified order."""
        feature_names = ['bidirectional_packets', 'bidirectional_bytes', 'protocol']
        extractor = FeatureExtractor(feature_names=feature_names)

        vector = extractor.extract_feature_vector(sample_flow)

        assert len(vector) == 3
        assert vector[0] == 100.0  # bidirectional_packets
        assert vector[1] == 50000.0  # bidirectional_bytes
        assert vector[2] == 6.0  # protocol (TCP)

    def test_missing_feature_returns_zero(self, sample_flow):
        """Missing features should return 0."""
        feature_names = ['bidirectional_packets', 'nonexistent_feature']
        extractor = FeatureExtractor(feature_names=feature_names)

        vector = extractor.extract_feature_vector(sample_flow)

        assert vector[0] == 100.0
        assert vector[1] == 0.0  # Missing feature

    def test_get_feature_names(self, sample_flow):
        """Should return sorted list of feature names."""
        extractor = FeatureExtractor()
        names = extractor.get_feature_names(sample_flow)

        assert isinstance(names, list)
        assert len(names) > 0
        assert names == sorted(names)  # Should be sorted
