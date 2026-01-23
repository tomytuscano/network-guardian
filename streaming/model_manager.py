"""Model version management and hot-swap deployment.

Handles model versioning, storage, and seamless model updates
without service interruption.
"""

import os
import json
import shutil
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import psycopg2
from psycopg2.extras import RealDictCursor

logger = logging.getLogger(__name__)


class ModelManager:
    """Manages model versions, storage, and deployment.

    Features:
    - Version control for models
    - PostgreSQL-backed model registry
    - Hot-swap model loading
    - Rollback capability
    """

    def __init__(
        self,
        models_dir: str | Path = "/app/models",
        postgres_host: str | None = None,
        postgres_port: int | None = None,
        postgres_db: str | None = None,
        postgres_user: str | None = None,
        postgres_password: str | None = None,
    ):
        """Initialize model manager.

        Args:
            models_dir: Directory for model storage
            postgres_*: PostgreSQL connection parameters
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # PostgreSQL configuration
        self.pg_config = {
            "host": postgres_host or os.environ.get("POSTGRES_HOST", "postgres"),
            "port": postgres_port or int(os.environ.get("POSTGRES_PORT", "5432")),
            "dbname": postgres_db or os.environ.get("POSTGRES_DB", "model_registry"),
            "user": postgres_user or os.environ.get("POSTGRES_USER", "registry"),
            "password": postgres_password or os.environ.get("POSTGRES_PASSWORD", ""),
        }

        # Current loaded model
        self._current_model: dict[str, Any] | None = None
        self._current_version: str | None = None
        self._model_lock = threading.RLock()

    def _get_connection(self) -> psycopg2.extensions.connection:
        """Get a PostgreSQL connection.

        Returns:
            Database connection
        """
        return psycopg2.connect(**self.pg_config)

    def register_model(
        self,
        version: str,
        model_path: str,
        metrics: dict[str, float],
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Register a new model version in the registry.

        Args:
            version: Model version string
            model_path: Path to saved model
            metrics: Model performance metrics
            metadata: Additional metadata

        Returns:
            Model ID from registry
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO model_versions
                    (version, model_path, metrics, metadata, created_at)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        version,
                        model_path,
                        json.dumps(metrics),
                        json.dumps(metadata or {}),
                        datetime.now(),
                    )
                )
                model_id = cur.fetchone()[0]
                conn.commit()

        logger.info(f"Registered model {version} with ID {model_id}")
        return model_id

    def activate_model(self, version: str) -> bool:
        """Activate a model version for production use.

        Args:
            version: Model version to activate

        Returns:
            True if activation successful
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                # Deactivate current model
                cur.execute(
                    "UPDATE model_versions SET is_active = FALSE WHERE is_active = TRUE"
                )

                # Activate new model
                cur.execute(
                    """
                    UPDATE model_versions
                    SET is_active = TRUE, activated_at = %s
                    WHERE version = %s
                    RETURNING id
                    """,
                    (datetime.now(), version)
                )

                result = cur.fetchone()
                if result is None:
                    logger.error(f"Model version {version} not found")
                    conn.rollback()
                    return False

                conn.commit()

        logger.info(f"Activated model version {version}")

        # Trigger hot reload
        self._load_model(version)
        return True

    def get_active_version(self) -> str | None:
        """Get the currently active model version.

        Returns:
            Active version string or None
        """
        with self._get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT version FROM model_versions WHERE is_active = TRUE"
                )
                result = cur.fetchone()

        return result["version"] if result else None

    def get_current_model(self) -> dict[str, Any] | None:
        """Get the currently loaded model.

        Returns:
            Model artifact dictionary or None
        """
        with self._model_lock:
            return self._current_model

    def get_current_version(self) -> str | None:
        """Get the currently loaded model version.

        Returns:
            Version string or None
        """
        with self._model_lock:
            return self._current_version

    def _load_model(self, version: str) -> bool:
        """Load a model version into memory.

        Args:
            version: Model version to load

        Returns:
            True if load successful
        """
        # Get model path from registry
        with self._get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT model_path FROM model_versions WHERE version = %s",
                    (version,)
                )
                result = cur.fetchone()

        if result is None:
            logger.error(f"Model version {version} not found in registry")
            return False

        model_path = result["model_path"]

        try:
            # Load model artifact
            artifact = joblib.load(model_path)

            with self._model_lock:
                self._current_model = artifact
                self._current_version = version

            logger.info(f"Loaded model version {version} from {model_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to load model {version}: {e}")
            return False

    def save_model(
        self,
        model_artifact: dict[str, Any],
        version: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Save a model artifact and register it.

        Args:
            model_artifact: Model artifact to save
            version: Version string
            metadata: Additional metadata

        Returns:
            Path to saved model
        """
        # Create version directory
        version_dir = self.models_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        model_path = version_dir / "model.pkl"
        joblib.dump(model_artifact, model_path)

        # Save metadata
        full_metadata = {
            "version": version,
            "created_at": datetime.now().isoformat(),
            **(metadata or {}),
        }
        metadata_path = version_dir / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(full_metadata, f, indent=2)

        # Extract metrics for registry
        metrics = {}
        if "model" in model_artifact:
            model = model_artifact["model"]
            if hasattr(model, "feature_importances_"):
                metrics["n_features"] = len(model.feature_importances_)
            if hasattr(model, "n_estimators"):
                metrics["n_estimators"] = model.n_estimators

        # Register in database
        self.register_model(
            version=version,
            model_path=str(model_path),
            metrics=metrics,
            metadata=full_metadata,
        )

        logger.info(f"Saved model version {version} to {model_path}")
        return str(model_path)

    def list_versions(self, limit: int = 10) -> list[dict[str, Any]]:
        """List available model versions.

        Args:
            limit: Maximum number of versions to return

        Returns:
            List of version records
        """
        with self._get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT version, model_path, metrics, is_active,
                           created_at, activated_at
                    FROM model_versions
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (limit,)
                )
                results = cur.fetchall()

        return [dict(r) for r in results]

    def rollback(self, to_version: str | None = None) -> bool:
        """Rollback to a previous model version.

        Args:
            to_version: Specific version to rollback to, or None for previous

        Returns:
            True if rollback successful
        """
        if to_version is None:
            # Get previous active version
            versions = self.list_versions(limit=2)
            if len(versions) < 2:
                logger.error("No previous version available for rollback")
                return False
            to_version = versions[1]["version"]

        logger.info(f"Rolling back to version {to_version}")
        return self.activate_model(to_version)

    def cleanup_old_versions(self, keep_count: int = 5) -> int:
        """Remove old model versions, keeping recent ones.

        Args:
            keep_count: Number of recent versions to keep

        Returns:
            Number of versions removed
        """
        versions = self.list_versions(limit=100)

        if len(versions) <= keep_count:
            return 0

        to_remove = versions[keep_count:]
        removed = 0

        for version_info in to_remove:
            if version_info["is_active"]:
                continue  # Never remove active version

            version = version_info["version"]
            model_path = Path(version_info["model_path"])

            try:
                # Remove from filesystem
                if model_path.parent.exists():
                    shutil.rmtree(model_path.parent)

                # Remove from registry
                with self._get_connection() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "DELETE FROM model_versions WHERE version = %s",
                            (version,)
                        )
                        conn.commit()

                removed += 1
                logger.info(f"Removed old model version {version}")

            except Exception as e:
                logger.error(f"Failed to remove version {version}: {e}")

        return removed

    def initialize(self) -> None:
        """Initialize model manager, loading active model if available."""
        active_version = self.get_active_version()
        if active_version:
            self._load_model(active_version)
        else:
            logger.warning("No active model version found")
