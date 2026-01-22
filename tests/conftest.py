"""Pytest fixtures for network traffic detection tests."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


@pytest.fixture
def sample_flow():
    """Create a mock NFStream flow object."""
    flow = MagicMock()

    # Basic flow attributes
    flow.bidirectional_packets = 100
    flow.bidirectional_bytes = 50000
    flow.bidirectional_duration_ms = 5000
    flow.src2dst_packets = 60
    flow.src2dst_bytes = 30000
    flow.dst2src_packets = 40
    flow.dst2src_bytes = 20000
    flow.protocol = 6  # TCP

    # Statistical features
    flow.bidirectional_min_ps = 64
    flow.bidirectional_max_ps = 1500
    flow.bidirectional_mean_ps = 500.0
    flow.bidirectional_stddev_ps = 200.0
    flow.bidirectional_min_piat_ms = 1
    flow.bidirectional_max_piat_ms = 1000
    flow.bidirectional_mean_piat_ms = 50.0
    flow.bidirectional_stddev_piat_ms = 30.0

    # SPLT data (first 10 packets)
    flow.splt_ps = [64, 128, 256, 512, 1024, 768, 512, 256, 128, 64]
    flow.splt_direction = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]

    # Identifiers (should be excluded)
    flow.src_ip = "192.168.1.100"
    flow.dst_ip = "10.0.0.1"
    flow.src_port = 54321
    flow.dst_port = 443
    flow.src_mac = "00:11:22:33:44:55"
    flow.dst_mac = "66:77:88:99:AA:BB"

    return flow


@pytest.fixture
def sample_features():
    """Sample feature dictionary."""
    return {
        'bidirectional_packets': 100.0,
        'bidirectional_bytes': 50000.0,
        'bidirectional_duration_ms': 5000.0,
        'src2dst_packets': 60.0,
        'src2dst_bytes': 30000.0,
        'dst2src_packets': 40.0,
        'dst2src_bytes': 20000.0,
        'protocol': 6.0,
        'payload_size_entropy': 3.5,
        'byte_ratio': 0.6,
        'packet_ratio': 0.6,
        'avg_packet_size': 500.0,
        'bytes_per_second': 10000.0,
        'packets_per_second': 20.0,
    }


@pytest.fixture
def sample_dataframe(sample_features):
    """Create sample training DataFrame."""
    # Create multiple samples with different labels
    data = []
    for label in range(4):  # Normal, VPN, Proxy, Torrent
        for _ in range(25):  # 25 samples each
            row = sample_features.copy()
            # Add some variance
            for key in row:
                row[key] = row[key] * (0.8 + np.random.random() * 0.4)
            row['label'] = label
            data.append(row)

    return pd.DataFrame(data)


@pytest.fixture
def mock_model():
    """Create a mock trained model artifact."""
    # Create minimal model
    X = np.random.rand(100, 14)
    y = np.random.randint(0, 4, 100)

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)

    scaler = StandardScaler()
    scaler.fit(X)

    feature_names = [
        'bidirectional_packets', 'bidirectional_bytes', 'bidirectional_duration_ms',
        'src2dst_packets', 'src2dst_bytes', 'dst2src_packets', 'dst2src_bytes',
        'protocol', 'payload_size_entropy', 'byte_ratio', 'packet_ratio',
        'avg_packet_size', 'bytes_per_second', 'packets_per_second'
    ]

    return {
        'model': model,
        'scaler': scaler,
        'feature_names': feature_names,
        'label_map': {0: 'Normal', 1: 'VPN', 2: 'Proxy', 3: 'Torrent'},
        'metadata': {
            'trained_at': '2024-01-01T00:00:00',
            'metrics': {'accuracy': 0.95},
        }
    }


@pytest.fixture
def temp_dir():
    """Create temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def temp_config(temp_dir):
    """Create temporary config file."""
    config_path = temp_dir / 'config.yaml'
    config_path.write_text("""
interface: eth0
confidence_threshold: 0.85
model_path: models/test_model.pkl
log_file: logs/test.log
""")
    return config_path
