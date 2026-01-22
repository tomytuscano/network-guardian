#!/usr/bin/env python3
"""Live Network Traffic Detector.

Monitors network interface for VPN, Proxy, and Torrent traffic using
a trained ML model. Features graceful shutdown, statistics collection,
and configurable thresholds.
"""

import argparse
import logging
import signal
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from nfstream import NFPlugin, NFStreamer

from .config import load_config
from .constants import LABEL_NAMES
from .features import FeatureExtractor


class Statistics:
    """Thread-safe statistics collector."""

    def __init__(self):
        self._lock = threading.Lock()
        self.flows_processed = 0
        self.detections = defaultdict(int)
        self.errors = 0
        self.start_time = time.time()

    def increment_flows(self) -> None:
        with self._lock:
            self.flows_processed += 1

    def record_detection(self, label: str) -> None:
        with self._lock:
            self.detections[label] += 1

    def record_error(self) -> None:
        with self._lock:
            self.errors += 1

    def get_summary(self) -> dict:
        with self._lock:
            elapsed = time.time() - self.start_time
            return {
                'flows_processed': self.flows_processed,
                'detections': dict(self.detections),
                'errors': self.errors,
                'uptime_seconds': elapsed,
                'flows_per_minute': (self.flows_processed / elapsed) * 60 if elapsed > 0 else 0,
            }


class NetworkGuardianPlugin(NFPlugin):
    """NFStream plugin for traffic classification."""

    def on_init(self, packet, flow):
        flow.udps.prediction = None
        flow.udps.confidence = 0.0

    def on_expire(self, flow):
        try:
            user_data = self.user_data
            extractor = user_data['extractor']
            model = user_data['model']
            scaler = user_data['scaler']
            label_map = user_data['label_map']
            threshold = user_data['threshold']
            stats = user_data['stats']
            logger = user_data['logger']

            # Extract features
            feature_vector = extractor.extract_feature_vector(flow)

            # Scale features
            scaled_vector = scaler.transform([feature_vector])

            # Predict
            probs = model.predict_proba(scaled_vector)[0]
            max_prob = float(np.max(probs))
            prediction_id = int(np.argmax(probs))

            stats.increment_flows()

            # Check confidence threshold
            if max_prob >= threshold:
                label = label_map.get(prediction_id, "Unknown")

                # Only log non-normal traffic
                if label != "Normal":
                    stats.record_detection(label)

                    log_msg = (
                        f"DETECTED: {label} | "
                        f"Confidence: {max_prob:.2f} | "
                        f"Source: {flow.src_ip}:{flow.src_port} | "
                        f"Dest: {flow.dst_ip}:{flow.dst_port} | "
                        f"Protocol: {flow.protocol} | "
                        f"Duration: {flow.bidirectional_duration_ms}ms | "
                        f"Bytes: {flow.bidirectional_bytes}"
                    )

                    print(f"[*] {log_msg}")
                    logger.info(log_msg)

        except AttributeError as e:
            # Missing feature - log but continue
            user_data['stats'].record_error()
            user_data['logger'].debug(f"Missing feature: {e}")
        except Exception as e:
            user_data['stats'].record_error()
            user_data['logger'].error(f"Error processing flow: {e}")


class NetworkGuardian:
    """Main detector class with lifecycle management."""

    def __init__(
        self,
        interface: str,
        model_path: Path,
        confidence_threshold: float = 0.90,
        log_file: Path | None = None,
        stats_interval: int = 60,
    ):
        self.interface = interface
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.log_file = log_file or Path('logs/network_detections.log')
        self.stats_interval = stats_interval

        self._streamer = None
        self._running = False
        self._stats = Statistics()
        self._stats_thread = None

        # Setup logging
        self._setup_logging()

        # Load model
        self._load_model()

    def _setup_logging(self) -> None:
        """Configure logging."""
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger('NetworkGuardian')
        self.logger.setLevel(logging.INFO)

        # File handler
        fh = logging.FileHandler(self.log_file)
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        ))
        self.logger.addHandler(fh)

        # Console handler for errors
        ch = logging.StreamHandler()
        ch.setLevel(logging.WARNING)
        ch.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
        self.logger.addHandler(ch)

    def _load_model(self) -> None:
        """Load model artifact."""
        print(f"Loading model from {self.model_path}...")

        artifact = joblib.load(self.model_path)

        self.model = artifact['model']
        self.scaler = artifact['scaler']
        self.feature_names = artifact['feature_names']
        self.label_map = artifact.get('label_map', LABEL_NAMES)

        # Create feature extractor with correct feature order
        self.extractor = FeatureExtractor(feature_names=self.feature_names)

        # Log model metadata
        metadata = artifact.get('metadata', {})
        if metadata:
            print(f"Model trained at: {metadata.get('trained_at', 'unknown')}")
            metrics = metadata.get('metrics', {})
            if metrics:
                print(f"Model accuracy: {metrics.get('accuracy', 'N/A'):.4f}")

    def _stats_reporter(self) -> None:
        """Periodically report statistics."""
        while self._running:
            time.sleep(self.stats_interval)
            if self._running:
                summary = self._stats.get_summary()
                self.logger.info(
                    f"STATS: Flows={summary['flows_processed']}, "
                    f"Detections={summary['detections']}, "
                    f"Errors={summary['errors']}, "
                    f"Rate={summary['flows_per_minute']:.1f}/min"
                )
                print(f"[STATS] {summary}")

    def start(self) -> None:
        """Start the detector."""
        self._running = True

        print(f"--- Network Guardian Active ---")
        print(f"Interface: {self.interface}")
        print(f"Confidence threshold: {self.confidence_threshold}")
        print(f"Log file: {self.log_file}")
        print("Press Ctrl+C to stop...")

        self.logger.info(
            f"Started monitoring interface {self.interface} "
            f"with threshold {self.confidence_threshold}"
        )

        # Start stats reporter thread
        self._stats_thread = threading.Thread(target=self._stats_reporter, daemon=True)
        self._stats_thread.start()

        # Create and start streamer
        self._streamer = NFStreamer(
            source=self.interface,
            statistical_analysis=True,
            splt_analysis=10,
            n_dissections=0,
            udps=NetworkGuardianPlugin(user_data={
                'model': self.model,
                'scaler': self.scaler,
                'extractor': self.extractor,
                'label_map': self.label_map,
                'threshold': self.confidence_threshold,
                'stats': self._stats,
                'logger': self.logger,
            })
        )

        try:
            for flow in self._streamer:
                if not self._running:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop the detector gracefully."""
        if not self._running:
            return

        self._running = False
        print("\nShutting down...")

        # Log final statistics
        summary = self._stats.get_summary()
        self.logger.info(f"Shutdown. Final stats: {summary}")
        print(f"\nFinal Statistics:")
        print(f"  Flows processed: {summary['flows_processed']}")
        print(f"  Detections: {summary['detections']}")
        print(f"  Errors: {summary['errors']}")
        print(f"  Uptime: {summary['uptime_seconds']:.1f}s")


def run_on_pcap(
    pcap_path: Path,
    model_path: Path,
    confidence_threshold: float = 0.90,
) -> list[dict]:
    """Run detection on a PCAP file (for testing).

    Args:
        pcap_path: Path to PCAP file
        model_path: Path to model artifact
        confidence_threshold: Minimum confidence for detection

    Returns:
        List of detection records
    """
    print(f"Processing {pcap_path}...")

    # Load model
    artifact = joblib.load(model_path)
    model = artifact['model']
    scaler = artifact['scaler']
    feature_names = artifact['feature_names']
    label_map = artifact.get('label_map', LABEL_NAMES)
    extractor = FeatureExtractor(feature_names=feature_names)

    detections = []

    streamer = NFStreamer(
        source=str(pcap_path),
        statistical_analysis=True,
        splt_analysis=10,
        n_dissections=0,
    )

    for flow in streamer:
        try:
            feature_vector = extractor.extract_feature_vector(flow)
            scaled_vector = scaler.transform([feature_vector])
            probs = model.predict_proba(scaled_vector)[0]
            max_prob = float(np.max(probs))
            prediction_id = int(np.argmax(probs))

            if max_prob >= confidence_threshold:
                label = label_map.get(prediction_id, "Unknown")
                detections.append({
                    'label': label,
                    'confidence': max_prob,
                    'src_ip': flow.src_ip,
                    'dst_ip': flow.dst_ip,
                    'src_port': flow.src_port,
                    'dst_port': flow.dst_port,
                    'protocol': flow.protocol,
                    'duration_ms': flow.bidirectional_duration_ms,
                    'bytes': flow.bidirectional_bytes,
                })
        except Exception as e:
            print(f"Error processing flow: {e}")

    return detections


def main():
    parser = argparse.ArgumentParser(
        description="Network traffic detector for VPN, Proxy, and Torrent traffic"
    )
    parser.add_argument(
        '-i', '--interface',
        help='Network interface to monitor (default: from config or eth0)'
    )
    parser.add_argument(
        '-m', '--model',
        type=Path,
        help='Path to model artifact (default: from config)'
    )
    parser.add_argument(
        '-t', '--threshold',
        type=float,
        help='Confidence threshold (default: 0.90)'
    )
    parser.add_argument(
        '-l', '--log-file',
        type=Path,
        help='Path to log file'
    )
    parser.add_argument(
        '--stats-interval',
        type=int,
        default=60,
        help='Statistics reporting interval in seconds (default: 60)'
    )
    parser.add_argument(
        '--pcap',
        type=Path,
        help='Run on PCAP file instead of live interface (for testing)'
    )
    parser.add_argument(
        '--config',
        type=Path,
        help='Path to configuration file'
    )

    args = parser.parse_args()

    # Load config
    config = load_config(str(args.config) if args.config else None)

    # Resolve settings with priority: CLI > env > config > defaults
    interface = args.interface or config.interface or 'eth0'
    model_path = args.model or Path(config.model_path or 'models/traffic_classifier.pkl')
    threshold = args.threshold if args.threshold is not None else (config.confidence_threshold or 0.90)
    log_file = args.log_file or Path(config.log_file or 'logs/network_detections.log')
    stats_interval = args.stats_interval or config.stats_interval or 60

    # Check model exists
    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        print("Run the training script first to create a model.")
        sys.exit(1)

    # PCAP mode for testing
    if args.pcap:
        if not args.pcap.exists():
            print(f"Error: PCAP file not found: {args.pcap}")
            sys.exit(1)

        detections = run_on_pcap(args.pcap, model_path, threshold)
        print(f"\nFound {len(detections)} detections:")
        for d in detections:
            print(f"  {d['label']} ({d['confidence']:.2f}): "
                  f"{d['src_ip']}:{d['src_port']} -> {d['dst_ip']}:{d['dst_port']}")
        return

    # Live detection mode
    guardian = NetworkGuardian(
        interface=interface,
        model_path=model_path,
        confidence_threshold=threshold,
        log_file=log_file,
        stats_interval=stats_interval,
    )

    # Setup signal handlers for graceful shutdown
    def signal_handler(signum, frame):
        guardian.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    guardian.start()


if __name__ == "__main__":
    main()
