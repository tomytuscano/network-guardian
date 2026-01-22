"""Tests for detector module."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import joblib
import pytest

from src.detector import NetworkGuardian, Statistics


class TestStatistics:
    """Tests for Statistics class."""

    def test_initial_state(self):
        """Initial statistics should be zero."""
        stats = Statistics()

        assert stats.flows_processed == 0
        assert len(stats.detections) == 0
        assert stats.errors == 0

    def test_increment_flows(self):
        """Should increment flow counter."""
        stats = Statistics()

        stats.increment_flows()
        stats.increment_flows()
        stats.increment_flows()

        assert stats.flows_processed == 3

    def test_record_detection(self):
        """Should record detections by label."""
        stats = Statistics()

        stats.record_detection('VPN')
        stats.record_detection('VPN')
        stats.record_detection('Torrent')

        assert stats.detections['VPN'] == 2
        assert stats.detections['Torrent'] == 1

    def test_record_error(self):
        """Should increment error counter."""
        stats = Statistics()

        stats.record_error()
        stats.record_error()

        assert stats.errors == 2

    def test_get_summary(self):
        """Should return complete summary dict."""
        stats = Statistics()
        stats.increment_flows()
        stats.record_detection('VPN')
        stats.record_error()

        summary = stats.get_summary()

        assert summary['flows_processed'] == 1
        assert summary['detections'] == {'VPN': 1}
        assert summary['errors'] == 1
        assert 'uptime_seconds' in summary
        assert 'flows_per_minute' in summary

    def test_thread_safety(self):
        """Statistics should be thread-safe."""
        import threading

        stats = Statistics()
        threads = []

        def increment_many():
            for _ in range(1000):
                stats.increment_flows()

        # Create 10 threads, each incrementing 1000 times
        for _ in range(10):
            t = threading.Thread(target=increment_many)
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        # Should be exactly 10000
        assert stats.flows_processed == 10000


class TestNetworkGuardian:
    """Tests for NetworkGuardian class."""

    def test_init_creates_logger(self, mock_model, temp_dir):
        """Should create logger on init."""
        model_path = temp_dir / 'model.pkl'
        joblib.dump(mock_model, model_path)

        guardian = NetworkGuardian(
            interface='eth0',
            model_path=model_path,
            log_file=temp_dir / 'test.log'
        )

        assert guardian.logger is not None

    def test_init_loads_model(self, mock_model, temp_dir):
        """Should load model artifact on init."""
        model_path = temp_dir / 'model.pkl'
        joblib.dump(mock_model, model_path)

        guardian = NetworkGuardian(
            interface='eth0',
            model_path=model_path,
            log_file=temp_dir / 'test.log'
        )

        assert guardian.model is not None
        assert guardian.scaler is not None
        assert guardian.feature_names == mock_model['feature_names']

    def test_init_creates_extractor(self, mock_model, temp_dir):
        """Should create feature extractor with correct names."""
        model_path = temp_dir / 'model.pkl'
        joblib.dump(mock_model, model_path)

        guardian = NetworkGuardian(
            interface='eth0',
            model_path=model_path,
            log_file=temp_dir / 'test.log'
        )

        assert guardian.extractor is not None
        assert guardian.extractor.feature_names == mock_model['feature_names']

    def test_uses_custom_threshold(self, mock_model, temp_dir):
        """Should use provided confidence threshold."""
        model_path = temp_dir / 'model.pkl'
        joblib.dump(mock_model, model_path)

        guardian = NetworkGuardian(
            interface='eth0',
            model_path=model_path,
            confidence_threshold=0.75,
            log_file=temp_dir / 'test.log'
        )

        assert guardian.confidence_threshold == 0.75

    def test_stop_logs_final_stats(self, mock_model, temp_dir):
        """Stop should log final statistics."""
        model_path = temp_dir / 'model.pkl'
        joblib.dump(mock_model, model_path)

        guardian = NetworkGuardian(
            interface='eth0',
            model_path=model_path,
            log_file=temp_dir / 'test.log'
        )

        # Simulate some activity
        guardian._running = True
        guardian._stats.increment_flows()
        guardian._stats.record_detection('VPN')

        guardian.stop()

        # Check log file was written
        assert (temp_dir / 'test.log').exists()


class TestConfigIntegration:
    """Tests for config integration."""

    def test_loads_config_file(self, temp_config):
        """Should load settings from config file."""
        from src.config import load_config

        config = load_config(str(temp_config))

        assert config.interface == 'eth0'
        assert config.confidence_threshold == 0.85

    def test_env_override(self, temp_config, monkeypatch):
        """Environment variables should override config file."""
        from src.config import load_config

        monkeypatch.setenv('NTD_INTERFACE', 'wlan0')
        monkeypatch.setenv('NTD_CONFIDENCE_THRESHOLD', '0.95')

        config = load_config(str(temp_config))

        assert config.interface == 'wlan0'
        assert config.confidence_threshold == 0.95
