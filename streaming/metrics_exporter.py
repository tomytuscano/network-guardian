"""Prometheus metrics exporter for Spark streaming job.

Pushes metrics to Prometheus Pushgateway for monitoring and alerting.
"""

import os
import time
from typing import Any
from collections import defaultdict

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    push_to_gateway,
)


class MetricsExporter:
    """Exports streaming job metrics to Prometheus Pushgateway."""

    def __init__(
        self,
        pushgateway_url: str | None = None,
        job_name: str = "spark-streaming",
        push_interval: int = 15,
    ):
        """Initialize metrics exporter.

        Args:
            pushgateway_url: URL of Prometheus Pushgateway
            job_name: Job name for Prometheus labels
            push_interval: Minimum seconds between pushes
        """
        self.pushgateway_url = pushgateway_url or os.environ.get(
            "PROMETHEUS_PUSHGATEWAY_URL", "http://pushgateway:9091"
        )
        self.job_name = job_name
        self.push_interval = push_interval
        self.last_push_time = 0

        # Create a registry for this exporter
        self.registry = CollectorRegistry()

        # Define metrics
        self._init_metrics()

        # Local counters for batch aggregation
        self._batch_counters: dict[str, float] = defaultdict(float)

    def _init_metrics(self) -> None:
        """Initialize Prometheus metrics."""
        # Flow processing metrics
        self.flows_processed = Counter(
            "ntd_flows_processed_total",
            "Total number of flows processed",
            ["status"],
            registry=self.registry,
        )

        self.flows_per_second = Gauge(
            "ntd_flows_per_second",
            "Current flow processing rate",
            registry=self.registry,
        )

        # Prediction metrics
        self.predictions_total = Counter(
            "ntd_predictions_total",
            "Total predictions by class",
            ["predicted_class"],
            registry=self.registry,
        )

        self.prediction_confidence = Histogram(
            "ntd_prediction_confidence",
            "Distribution of prediction confidence scores",
            ["predicted_class"],
            buckets=[0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0],
            registry=self.registry,
        )

        self.alerts_total = Counter(
            "ntd_alerts_total",
            "Total alerts triggered",
            ["alert_type", "predicted_class"],
            registry=self.registry,
        )

        # Performance metrics
        self.inference_latency = Histogram(
            "ntd_inference_latency_seconds",
            "Model inference latency in seconds",
            buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
            registry=self.registry,
        )

        self.batch_processing_time = Histogram(
            "ntd_batch_processing_seconds",
            "Batch processing time in seconds",
            buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
            registry=self.registry,
        )

        self.batch_size = Gauge(
            "ntd_batch_size",
            "Current batch size",
            registry=self.registry,
        )

        # Model metrics
        self.model_version = Gauge(
            "ntd_model_version_info",
            "Currently loaded model version",
            ["version"],
            registry=self.registry,
        )

        self.model_load_time = Gauge(
            "ntd_model_load_timestamp",
            "Timestamp when current model was loaded",
            registry=self.registry,
        )

        # Kafka consumer metrics
        self.kafka_lag = Gauge(
            "ntd_kafka_consumer_lag",
            "Kafka consumer lag by partition",
            ["topic", "partition"],
            registry=self.registry,
        )

        # Concept drift indicators
        self.avg_confidence = Gauge(
            "ntd_avg_confidence",
            "Rolling average prediction confidence (concept drift indicator)",
            registry=self.registry,
        )

        # Error metrics
        self.errors_total = Counter(
            "ntd_errors_total",
            "Total errors by type",
            ["error_type"],
            registry=self.registry,
        )

    def record_flow_processed(self, status: str = "success") -> None:
        """Record a flow being processed.

        Args:
            status: Processing status (success, error, skipped)
        """
        self.flows_processed.labels(status=status).inc()

    def record_prediction(
        self,
        predicted_class: str,
        confidence: float,
        is_alert: bool = False,
        alert_type: str | None = None,
    ) -> None:
        """Record a prediction result.

        Args:
            predicted_class: Predicted traffic class
            confidence: Prediction confidence score
            is_alert: Whether this triggered an alert
            alert_type: Type of alert if triggered
        """
        self.predictions_total.labels(predicted_class=predicted_class).inc()
        self.prediction_confidence.labels(predicted_class=predicted_class).observe(confidence)

        if is_alert and alert_type:
            self.alerts_total.labels(
                alert_type=alert_type,
                predicted_class=predicted_class
            ).inc()

    def record_inference_latency(self, latency_seconds: float) -> None:
        """Record model inference latency.

        Args:
            latency_seconds: Inference time in seconds
        """
        self.inference_latency.observe(latency_seconds)

    def record_batch(
        self,
        batch_size: int,
        processing_time: float,
        flows_per_second: float,
    ) -> None:
        """Record batch processing metrics.

        Args:
            batch_size: Number of flows in batch
            processing_time: Total batch processing time in seconds
            flows_per_second: Processing rate
        """
        self.batch_size.set(batch_size)
        self.batch_processing_time.observe(processing_time)
        self.flows_per_second.set(flows_per_second)

    def record_model_version(self, version: str) -> None:
        """Record current model version.

        Args:
            version: Model version string
        """
        self.model_version.labels(version=version).set(1)
        self.model_load_time.set(time.time())

    def record_avg_confidence(self, avg_confidence: float) -> None:
        """Record rolling average confidence for drift detection.

        Args:
            avg_confidence: Average confidence score
        """
        self.avg_confidence.set(avg_confidence)

    def record_kafka_lag(self, topic: str, partition: int, lag: int) -> None:
        """Record Kafka consumer lag.

        Args:
            topic: Kafka topic name
            partition: Partition number
            lag: Consumer lag
        """
        self.kafka_lag.labels(topic=topic, partition=str(partition)).set(lag)

    def record_error(self, error_type: str) -> None:
        """Record an error occurrence.

        Args:
            error_type: Type of error
        """
        self.errors_total.labels(error_type=error_type).inc()

    def push_metrics(self, force: bool = False) -> bool:
        """Push metrics to Pushgateway.

        Args:
            force: Force push regardless of interval

        Returns:
            True if metrics were pushed, False otherwise
        """
        current_time = time.time()
        if not force and (current_time - self.last_push_time) < self.push_interval:
            return False

        try:
            push_to_gateway(
                self.pushgateway_url,
                job=self.job_name,
                registry=self.registry,
            )
            self.last_push_time = current_time
            return True
        except Exception as e:
            print(f"Failed to push metrics: {e}")
            return False


# Singleton instance for global access
_metrics_exporter: MetricsExporter | None = None


def get_metrics_exporter(**kwargs: Any) -> MetricsExporter:
    """Get or create the global metrics exporter instance.

    Args:
        **kwargs: Arguments to pass to MetricsExporter constructor

    Returns:
        MetricsExporter instance
    """
    global _metrics_exporter
    if _metrics_exporter is None:
        _metrics_exporter = MetricsExporter(**kwargs)
    return _metrics_exporter
