"""Model registry interface for PostgreSQL storage.

Provides a clean interface for model version management
with PostgreSQL backend storage.
"""

import os
import json
import logging
from datetime import datetime
from typing import Any, Generator
from contextlib import contextmanager

import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2.pool import ThreadedConnectionPool

logger = logging.getLogger(__name__)


class ModelRegistry:
    """PostgreSQL-backed model registry.

    Stores model metadata, versions, and training history.
    Supports querying by version, metrics, and deployment status.
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        database: str | None = None,
        user: str | None = None,
        password: str | None = None,
        min_connections: int = 1,
        max_connections: int = 10,
    ):
        """Initialize model registry.

        Args:
            host: PostgreSQL host
            port: PostgreSQL port
            database: Database name
            user: Database user
            password: Database password
            min_connections: Minimum pool connections
            max_connections: Maximum pool connections
        """
        self.config = {
            "host": host or os.environ.get("POSTGRES_HOST", "postgres"),
            "port": port or int(os.environ.get("POSTGRES_PORT", "5432")),
            "database": database or os.environ.get("POSTGRES_DB", "model_registry"),
            "user": user or os.environ.get("POSTGRES_USER", "registry"),
            "password": password or os.environ.get("POSTGRES_PASSWORD", ""),
        }

        self._pool: ThreadedConnectionPool | None = None
        self._min_connections = min_connections
        self._max_connections = max_connections

    def connect(self) -> None:
        """Initialize the connection pool."""
        self._pool = ThreadedConnectionPool(
            minconn=self._min_connections,
            maxconn=self._max_connections,
            **self.config
        )
        logger.info("Model registry connection pool initialized")

    def close(self) -> None:
        """Close all connections."""
        if self._pool:
            self._pool.closeall()
            self._pool = None

    @contextmanager
    def get_connection(self) -> Generator[psycopg2.extensions.connection, None, None]:
        """Get a connection from the pool.

        Yields:
            Database connection
        """
        if self._pool is None:
            self.connect()

        conn = self._pool.getconn()
        try:
            yield conn
        finally:
            self._pool.putconn(conn)

    def create_model(
        self,
        name: str,
        description: str | None = None,
        tags: list[str] | None = None,
    ) -> int:
        """Create a new model entry.

        Args:
            name: Model name
            description: Model description
            tags: Optional tags for categorization

        Returns:
            Model ID
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO models (name, description, tags, created_at)
                    VALUES (%s, %s, %s, %s)
                    RETURNING id
                    """,
                    (name, description, tags or [], datetime.now())
                )
                model_id = cur.fetchone()[0]
                conn.commit()

        logger.info(f"Created model '{name}' with ID {model_id}")
        return model_id

    def register_version(
        self,
        model_id: int,
        version: str,
        model_path: str,
        metrics: dict[str, float],
        hyperparameters: dict[str, Any] | None = None,
        training_data_info: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Register a new model version.

        Args:
            model_id: Parent model ID
            version: Version string
            model_path: Path to serialized model
            metrics: Performance metrics
            hyperparameters: Training hyperparameters
            training_data_info: Info about training data
            metadata: Additional metadata

        Returns:
            Version ID
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO model_versions
                    (model_id, version, model_path, metrics, hyperparameters,
                     training_data_info, metadata, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        model_id,
                        version,
                        model_path,
                        json.dumps(metrics),
                        json.dumps(hyperparameters or {}),
                        json.dumps(training_data_info or {}),
                        json.dumps(metadata or {}),
                        datetime.now(),
                    )
                )
                version_id = cur.fetchone()[0]
                conn.commit()

        logger.info(f"Registered version {version} for model {model_id}")
        return version_id

    def get_version(self, version_id: int) -> dict[str, Any] | None:
        """Get a model version by ID.

        Args:
            version_id: Version ID

        Returns:
            Version record or None
        """
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT v.*, m.name as model_name
                    FROM model_versions v
                    JOIN models m ON v.model_id = m.id
                    WHERE v.id = %s
                    """,
                    (version_id,)
                )
                result = cur.fetchone()

        return dict(result) if result else None

    def get_version_by_name(
        self,
        model_name: str,
        version: str,
    ) -> dict[str, Any] | None:
        """Get a model version by model name and version string.

        Args:
            model_name: Model name
            version: Version string

        Returns:
            Version record or None
        """
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT v.*, m.name as model_name
                    FROM model_versions v
                    JOIN models m ON v.model_id = m.id
                    WHERE m.name = %s AND v.version = %s
                    """,
                    (model_name, version)
                )
                result = cur.fetchone()

        return dict(result) if result else None

    def get_active_version(self, model_name: str) -> dict[str, Any] | None:
        """Get the active version for a model.

        Args:
            model_name: Model name

        Returns:
            Active version record or None
        """
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT v.*, m.name as model_name
                    FROM model_versions v
                    JOIN models m ON v.model_id = m.id
                    WHERE m.name = %s AND v.is_active = TRUE
                    """,
                    (model_name,)
                )
                result = cur.fetchone()

        return dict(result) if result else None

    def set_active_version(self, model_name: str, version: str) -> bool:
        """Set the active version for a model.

        Args:
            model_name: Model name
            version: Version to activate

        Returns:
            True if successful
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                # Get model ID
                cur.execute(
                    "SELECT id FROM models WHERE name = %s",
                    (model_name,)
                )
                result = cur.fetchone()
                if not result:
                    logger.error(f"Model '{model_name}' not found")
                    return False
                model_id = result[0]

                # Deactivate all versions
                cur.execute(
                    """
                    UPDATE model_versions
                    SET is_active = FALSE
                    WHERE model_id = %s
                    """,
                    (model_id,)
                )

                # Activate specified version
                cur.execute(
                    """
                    UPDATE model_versions
                    SET is_active = TRUE, activated_at = %s
                    WHERE model_id = %s AND version = %s
                    RETURNING id
                    """,
                    (datetime.now(), model_id, version)
                )

                result = cur.fetchone()
                if not result:
                    conn.rollback()
                    logger.error(f"Version '{version}' not found for model '{model_name}'")
                    return False

                conn.commit()

        logger.info(f"Activated version {version} for model {model_name}")
        return True

    def list_versions(
        self,
        model_name: str,
        limit: int = 20,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List versions for a model.

        Args:
            model_name: Model name
            limit: Maximum results
            offset: Result offset

        Returns:
            List of version records
        """
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT v.*
                    FROM model_versions v
                    JOIN models m ON v.model_id = m.id
                    WHERE m.name = %s
                    ORDER BY v.created_at DESC
                    LIMIT %s OFFSET %s
                    """,
                    (model_name, limit, offset)
                )
                results = cur.fetchall()

        return [dict(r) for r in results]

    def record_feedback(
        self,
        version_id: int,
        flow_id: str,
        original_prediction: int,
        corrected_label: int,
        confidence: float,
        features: dict[str, float],
        labeler_id: str | None = None,
        notes: str | None = None,
    ) -> int:
        """Record human feedback for a prediction.

        Args:
            version_id: Model version that made the prediction
            flow_id: Flow identifier
            original_prediction: Model's prediction
            corrected_label: Human-corrected label
            confidence: Model's confidence score
            features: Feature values
            labeler_id: ID of person providing feedback
            notes: Additional notes

        Returns:
            Feedback ID
        """
        is_correct = original_prediction == corrected_label

        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO model_feedback
                    (version_id, flow_id, original_prediction, corrected_label,
                     is_correct, confidence, features, labeler_id, notes, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        version_id,
                        flow_id,
                        original_prediction,
                        corrected_label,
                        is_correct,
                        confidence,
                        json.dumps(features),
                        labeler_id,
                        notes,
                        datetime.now(),
                    )
                )
                feedback_id = cur.fetchone()[0]
                conn.commit()

        return feedback_id

    def get_feedback_stats(self, version_id: int) -> dict[str, Any]:
        """Get feedback statistics for a model version.

        Args:
            version_id: Model version ID

        Returns:
            Statistics dictionary
        """
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT
                        COUNT(*) as total_feedback,
                        SUM(CASE WHEN is_correct THEN 1 ELSE 0 END) as correct_count,
                        AVG(confidence) as avg_confidence,
                        MIN(created_at) as first_feedback,
                        MAX(created_at) as last_feedback
                    FROM model_feedback
                    WHERE version_id = %s
                    """,
                    (version_id,)
                )
                result = cur.fetchone()

        stats = dict(result)
        total = stats["total_feedback"] or 0
        correct = stats["correct_count"] or 0
        stats["accuracy"] = correct / total if total > 0 else None

        return stats

    def get_feedback_for_retraining(
        self,
        model_name: str,
        limit: int = 10000,
    ) -> list[dict[str, Any]]:
        """Get feedback samples for retraining.

        Args:
            model_name: Model name
            limit: Maximum samples to return

        Returns:
            List of feedback records with features
        """
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT f.*
                    FROM model_feedback f
                    JOIN model_versions v ON f.version_id = v.id
                    JOIN models m ON v.model_id = m.id
                    WHERE m.name = %s
                    ORDER BY f.created_at DESC
                    LIMIT %s
                    """,
                    (model_name, limit)
                )
                results = cur.fetchall()

        return [dict(r) for r in results]
