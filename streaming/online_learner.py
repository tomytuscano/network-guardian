"""Online learning module for continuous model improvement.

Implements mini-batch retraining based on human feedback collected
through the label service. Supports concept drift detection and
automatic model updates.
"""

import os
import json
import logging
import threading
import time
from datetime import datetime, timedelta
from typing import Any
from dataclasses import dataclass, field

import numpy as np
from kafka import KafkaConsumer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

from model_manager import ModelManager
from metrics_exporter import get_metrics_exporter

logger = logging.getLogger(__name__)


@dataclass
class FeedbackSample:
    """Represents a single feedback sample for retraining."""
    flow_id: str
    features: dict[str, float]
    original_prediction: int
    corrected_label: int
    confidence: float
    timestamp: datetime
    is_correct: bool


@dataclass
class RetrainingBuffer:
    """Buffer for accumulating feedback samples before retraining."""
    samples: list[FeedbackSample] = field(default_factory=list)
    correct_count: int = 0
    incorrect_count: int = 0
    last_retrain_time: datetime = field(default_factory=datetime.now)

    def add_sample(self, sample: FeedbackSample) -> None:
        """Add a sample to the buffer."""
        self.samples.append(sample)
        if sample.is_correct:
            self.correct_count += 1
        else:
            self.incorrect_count += 1

    def clear(self) -> None:
        """Clear the buffer after retraining."""
        self.samples.clear()
        self.correct_count = 0
        self.incorrect_count = 0
        self.last_retrain_time = datetime.now()

    @property
    def size(self) -> int:
        return len(self.samples)

    @property
    def accuracy(self) -> float:
        """Calculate accuracy from feedback."""
        total = self.correct_count + self.incorrect_count
        if total == 0:
            return 1.0
        return self.correct_count / total


class OnlineLearner:
    """Handles online learning and model updates based on feedback.

    Implements a hybrid approach:
    1. Collects human feedback from Kafka topic
    2. Buffers samples until threshold is reached
    3. Triggers retraining with combined historical + new data
    4. Validates new model before deployment
    5. Hot-swaps model in production
    """

    def __init__(
        self,
        model_manager: ModelManager,
        kafka_bootstrap_servers: str | None = None,
        feedback_topic: str = "model-feedback",
        min_samples: int = 1000,
        retrain_interval_hours: int = 6,
        accuracy_threshold: float = 0.85,
        drift_confidence_threshold: float = 0.75,
    ):
        """Initialize online learner.

        Args:
            model_manager: Model manager for version control
            kafka_bootstrap_servers: Kafka connection string
            feedback_topic: Topic for feedback messages
            min_samples: Minimum samples before retraining
            retrain_interval_hours: Maximum hours between retrains
            accuracy_threshold: Minimum accuracy for model acceptance
            drift_confidence_threshold: Confidence below which indicates drift
        """
        self.model_manager = model_manager
        self.kafka_bootstrap_servers = kafka_bootstrap_servers or os.environ.get(
            "KAFKA_BOOTSTRAP_SERVERS", "kafka:29092"
        )
        self.feedback_topic = feedback_topic
        self.min_samples = min_samples
        self.retrain_interval = timedelta(hours=retrain_interval_hours)
        self.accuracy_threshold = accuracy_threshold
        self.drift_confidence_threshold = drift_confidence_threshold

        self.buffer = RetrainingBuffer()
        self.metrics = get_metrics_exporter()
        self.consumer: KafkaConsumer | None = None
        self._running = False
        self._thread: threading.Thread | None = None

        # Rolling window for confidence tracking (drift detection)
        self._confidence_window: list[float] = []
        self._window_size = 1000

    def start(self) -> None:
        """Start the online learning background thread."""
        if self._running:
            logger.warning("Online learner already running")
            return

        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("Online learner started")

    def stop(self) -> None:
        """Stop the online learning background thread."""
        self._running = False
        if self.consumer:
            self.consumer.close()
        if self._thread:
            self._thread.join(timeout=10)
        logger.info("Online learner stopped")

    def _run_loop(self) -> None:
        """Main processing loop."""
        self.consumer = KafkaConsumer(
            self.feedback_topic,
            bootstrap_servers=self.kafka_bootstrap_servers,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            group_id="online-learner",
            auto_offset_reset="earliest",
            enable_auto_commit=True,
        )

        logger.info(f"Consuming from {self.feedback_topic}")

        while self._running:
            try:
                # Poll for messages with timeout
                messages = self.consumer.poll(timeout_ms=1000)

                for topic_partition, records in messages.items():
                    for record in records:
                        self._process_feedback(record.value)

                # Check if retraining is needed
                if self._should_retrain():
                    self._trigger_retraining()

            except Exception as e:
                logger.error(f"Error in online learning loop: {e}")
                self.metrics.record_error("online_learning_error")
                time.sleep(5)  # Back off on error

    def _process_feedback(self, feedback: dict[str, Any]) -> None:
        """Process a single feedback message.

        Args:
            feedback: Parsed feedback message from Kafka
        """
        try:
            sample = FeedbackSample(
                flow_id=feedback["flow_id"],
                features=feedback["features"],
                original_prediction=feedback["original_prediction"],
                corrected_label=feedback["corrected_label"],
                confidence=feedback["original_confidence"],
                timestamp=datetime.fromtimestamp(feedback["timestamp"] / 1000),
                is_correct=feedback["is_correct"],
            )

            self.buffer.add_sample(sample)

            # Update confidence window for drift detection
            self._confidence_window.append(sample.confidence)
            if len(self._confidence_window) > self._window_size:
                self._confidence_window.pop(0)

            logger.debug(f"Processed feedback for flow {sample.flow_id}")

        except KeyError as e:
            logger.error(f"Invalid feedback message, missing key: {e}")
            self.metrics.record_error("invalid_feedback")

    def _should_retrain(self) -> bool:
        """Check if retraining should be triggered.

        Returns:
            True if retraining conditions are met
        """
        # Check minimum samples
        if self.buffer.size < self.min_samples:
            return False

        # Check time since last retrain
        time_since_retrain = datetime.now() - self.buffer.last_retrain_time
        if time_since_retrain < self.retrain_interval:
            # Only retrain early if accuracy is significantly degraded
            if self.buffer.accuracy >= self.accuracy_threshold:
                return False

        return True

    def _trigger_retraining(self) -> None:
        """Trigger model retraining with buffered samples."""
        logger.info(f"Triggering retraining with {self.buffer.size} samples")
        logger.info(f"Current feedback accuracy: {self.buffer.accuracy:.2%}")

        try:
            # Prepare training data from feedback
            X, y = self._prepare_training_data()

            # Load current model for comparison
            current_model = self.model_manager.get_current_model()

            # Train new model
            new_model = self._train_model(X, y)

            # Validate new model
            if self._validate_model(new_model, X, y):
                # Save and deploy new model
                version = datetime.now().strftime("%Y%m%d_%H%M%S")
                self.model_manager.save_model(
                    new_model,
                    version=version,
                    metadata={
                        "training_samples": len(X),
                        "feedback_accuracy": self.buffer.accuracy,
                        "retrain_type": "online_learning",
                    }
                )
                self.model_manager.activate_model(version)
                self.metrics.record_model_version(version)

                logger.info(f"New model {version} deployed successfully")
            else:
                logger.warning("New model failed validation, keeping current model")
                self.metrics.record_error("model_validation_failed")

            # Clear buffer regardless of outcome
            self.buffer.clear()

        except Exception as e:
            logger.error(f"Retraining failed: {e}")
            self.metrics.record_error("retraining_failed")

    def _prepare_training_data(self) -> tuple[np.ndarray, np.ndarray]:
        """Prepare training data from feedback buffer.

        Returns:
            Tuple of (features array, labels array)
        """
        # Get feature names from first sample
        if not self.buffer.samples:
            raise ValueError("No samples in buffer")

        feature_names = sorted(self.buffer.samples[0].features.keys())

        X = []
        y = []

        for sample in self.buffer.samples:
            features = [sample.features.get(name, 0.0) for name in feature_names]
            X.append(features)
            y.append(sample.corrected_label)

        return np.array(X), np.array(y)

    def _train_model(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """Train a new model on the provided data.

        Args:
            X: Feature array
            y: Label array

        Returns:
            Trained model artifact
        """
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Train RandomForest with same hyperparameters as original
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )
        model.fit(X_scaled, y)

        return {
            "model": model,
            "scaler": scaler,
        }

    def _validate_model(
        self,
        model_artifact: dict[str, Any],
        X: np.ndarray,
        y: np.ndarray,
    ) -> bool:
        """Validate new model meets quality threshold.

        Args:
            model_artifact: Trained model artifact
            X: Validation features
            y: Validation labels

        Returns:
            True if model passes validation
        """
        model = model_artifact["model"]
        scaler = model_artifact["scaler"]

        X_scaled = scaler.transform(X)

        # Cross-validation
        cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring="accuracy")
        mean_accuracy = cv_scores.mean()

        logger.info(f"New model CV accuracy: {mean_accuracy:.2%} (+/- {cv_scores.std() * 2:.2%})")

        return mean_accuracy >= self.accuracy_threshold

    def detect_concept_drift(self) -> bool:
        """Detect if concept drift is occurring.

        Uses rolling average confidence as an indicator.
        Low confidence suggests the model is uncertain, which may
        indicate the data distribution has changed.

        Returns:
            True if drift is detected
        """
        if len(self._confidence_window) < self._window_size // 2:
            return False

        avg_confidence = np.mean(self._confidence_window)
        self.metrics.record_avg_confidence(avg_confidence)

        if avg_confidence < self.drift_confidence_threshold:
            logger.warning(
                f"Potential concept drift detected: "
                f"avg confidence {avg_confidence:.2%} < {self.drift_confidence_threshold:.2%}"
            )
            return True

        return False

    def get_status(self) -> dict[str, Any]:
        """Get current status of the online learner.

        Returns:
            Status dictionary
        """
        return {
            "running": self._running,
            "buffer_size": self.buffer.size,
            "buffer_accuracy": self.buffer.accuracy,
            "time_since_retrain": str(datetime.now() - self.buffer.last_retrain_time),
            "min_samples_threshold": self.min_samples,
            "samples_until_retrain": max(0, self.min_samples - self.buffer.size),
            "concept_drift_detected": self.detect_concept_drift(),
            "avg_confidence": np.mean(self._confidence_window) if self._confidence_window else None,
        }
