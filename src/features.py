"""Feature extraction module for network traffic classification.

This module provides consistent feature extraction for both training and inference,
ensuring feature parity between the two phases.
"""

import math
from collections import Counter
from typing import Any

import numpy as np

from .constants import EXCLUDE_FEATURES


def calculate_entropy(data: bytes | list[int]) -> float:
    """Calculate Shannon entropy of byte data.

    Args:
        data: Raw bytes or list of byte values (0-255)

    Returns:
        Shannon entropy value between 0 and 8 (for byte data)
    """
    if not data:
        return 0.0

    # Convert to bytes if list
    if isinstance(data, list):
        # Clamp values to valid byte range
        data = bytes(max(0, min(255, int(v))) for v in data if v is not None)

    if len(data) == 0:
        return 0.0

    byte_counts = Counter(data)
    total = len(data)
    entropy = 0.0

    for count in byte_counts.values():
        if count > 0:
            prob = count / total
            entropy -= prob * math.log2(prob)

    return entropy


def calculate_payload_entropy_from_splt(splt_ps: list[int] | None, splt_direction: list[int] | None = None) -> float:
    """Calculate entropy from SPLT packet size data.

    This uses packet sizes as a proxy for payload entropy since NFStream
    doesn't provide raw payload access. Higher variance in sizes often
    correlates with encrypted/tunneled traffic.

    Args:
        splt_ps: List of first N packet sizes from SPLT analysis
        splt_direction: Optional packet directions for bidirectional analysis

    Returns:
        Entropy value based on packet size distribution
    """
    if not splt_ps:
        return 0.0

    # Filter out zero-size packets and limit to 256 values for entropy calc
    sizes = [s for s in splt_ps if s and s > 0][:256]
    if not sizes:
        return 0.0

    # Normalize sizes to byte range (0-255) for entropy calculation
    max_size = max(sizes) if sizes else 1
    if max_size > 255:
        normalized = [int((s / max_size) * 255) for s in sizes]
    else:
        normalized = sizes

    return calculate_entropy(normalized)


class FeatureExtractor:
    """Extracts features from network flows for ML classification.

    This class ensures consistent feature extraction between training
    and inference phases.
    """

    def __init__(self, feature_names: list[str] | None = None):
        """Initialize feature extractor.

        Args:
            feature_names: Optional list of feature names in specific order.
                          If provided, extract_features() will return features
                          in this exact order.
        """
        self.feature_names = feature_names
        self._exclude = EXCLUDE_FEATURES

    def extract_from_flow(self, flow: Any) -> dict[str, float]:
        """Extract all numeric features from an NFStream flow object.

        Args:
            flow: NFStream flow object

        Returns:
            Dictionary mapping feature names to values
        """
        features = {}

        # Extract all numeric features from flow
        for attr in dir(flow):
            if attr.startswith('_') or attr in self._exclude:
                continue

            try:
                value = getattr(flow, attr)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    features[attr] = float(value)
            except (AttributeError, TypeError):
                continue

        # Add engineered features
        features.update(self._engineer_features(flow, features))

        return features

    def _engineer_features(self, flow: Any, base_features: dict[str, float]) -> dict[str, float]:
        """Calculate additional engineered features.

        Args:
            flow: NFStream flow object
            base_features: Already extracted base features

        Returns:
            Dictionary of engineered features
        """
        engineered = {}

        # Payload entropy from SPLT data
        if hasattr(flow, 'splt_ps') and flow.splt_ps:
            splt_direction = getattr(flow, 'splt_direction', None)
            engineered['payload_size_entropy'] = calculate_payload_entropy_from_splt(
                flow.splt_ps, splt_direction
            )

        # Bidirectional byte ratio (upload vs download pattern)
        src2dst = base_features.get('src2dst_bytes', 0)
        dst2src = base_features.get('dst2src_bytes', 0)
        total_bytes = src2dst + dst2src
        if total_bytes > 0:
            engineered['byte_ratio'] = src2dst / total_bytes
        else:
            engineered['byte_ratio'] = 0.5

        # Packet ratio
        src2dst_pkts = base_features.get('src2dst_packets', 0)
        dst2src_pkts = base_features.get('dst2src_packets', 0)
        total_pkts = src2dst_pkts + dst2src_pkts
        if total_pkts > 0:
            engineered['packet_ratio'] = src2dst_pkts / total_pkts
        else:
            engineered['packet_ratio'] = 0.5

        # Average packet size
        if total_pkts > 0:
            engineered['avg_packet_size'] = total_bytes / total_pkts
        else:
            engineered['avg_packet_size'] = 0.0

        # Bytes per second (throughput)
        duration_ms = base_features.get('bidirectional_duration_ms', 0)
        if duration_ms > 0:
            engineered['bytes_per_second'] = (total_bytes * 1000) / duration_ms
            engineered['packets_per_second'] = (total_pkts * 1000) / duration_ms
        else:
            engineered['bytes_per_second'] = 0.0
            engineered['packets_per_second'] = 0.0

        return engineered

    def extract_feature_vector(self, flow: Any) -> list[float]:
        """Extract features as an ordered vector for model prediction.

        Args:
            flow: NFStream flow object

        Returns:
            List of feature values in the order specified by self.feature_names

        Raises:
            ValueError: If feature_names not set
        """
        if self.feature_names is None:
            raise ValueError("feature_names must be set for vector extraction")

        features = self.extract_from_flow(flow)

        # Build vector in correct order, using 0.0 for missing features
        vector = []
        for name in self.feature_names:
            value = features.get(name, 0.0)
            # Handle NaN/inf values
            if not np.isfinite(value):
                value = 0.0
            vector.append(value)

        return vector

    def get_feature_names(self, flow: Any) -> list[str]:
        """Get list of feature names from a sample flow.

        Args:
            flow: Sample NFStream flow object

        Returns:
            Sorted list of feature names
        """
        features = self.extract_from_flow(flow)
        return sorted(features.keys())
