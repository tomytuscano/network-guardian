#!/usr/bin/env python3
"""Export sklearn model to Spark ML format.

Converts the trained scikit-learn RandomForest model to Spark ML format
for use in the streaming inference pipeline.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def convert_sklearn_to_spark(
    sklearn_model_path: Path,
    spark_model_path: Path,
    model_version: str | None = None,
) -> dict:
    """Convert sklearn model to Spark ML format.

    This creates a Spark ML compatible model directory structure.
    Note: For full Spark ML compatibility, we save the model parameters
    and recreate it in Spark. For complex models, consider using
    spark-sklearn or MLeap for more robust conversion.

    Args:
        sklearn_model_path: Path to sklearn model pickle file
        spark_model_path: Output path for Spark ML model
        model_version: Optional version string

    Returns:
        Dictionary with conversion metadata
    """
    print(f"Loading sklearn model from {sklearn_model_path}")

    # Load the sklearn model artifact
    artifact = joblib.load(sklearn_model_path)

    model = artifact["model"]
    scaler = artifact["scaler"]
    feature_names = artifact["feature_names"]
    metadata = artifact.get("metadata", {})

    print(f"Model type: {type(model).__name__}")
    print(f"Number of features: {len(feature_names)}")
    print(f"Number of estimators: {model.n_estimators}")

    # Create output directory
    spark_model_path.mkdir(parents=True, exist_ok=True)

    # Generate version if not provided
    if model_version is None:
        model_version = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save model parameters for Spark reconstruction
    model_params = {
        "n_estimators": model.n_estimators,
        "max_depth": model.max_depth,
        "min_samples_split": model.min_samples_split,
        "min_samples_leaf": model.min_samples_leaf,
        "n_classes": len(model.classes_),
        "classes": model.classes_.tolist(),
        "feature_importances": model.feature_importances_.tolist(),
    }

    # Save scaler parameters
    scaler_params = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "var": scaler.var_.tolist(),
    }

    # Extract tree parameters for potential native Spark reconstruction
    # This is a simplified export - for production, use MLeap or spark-sklearn
    trees_data = []
    for i, tree in enumerate(model.estimators_):
        tree_data = {
            "tree_index": i,
            "n_nodes": tree.tree_.node_count,
            "max_depth": tree.tree_.max_depth,
            "feature": tree.tree_.feature.tolist(),
            "threshold": tree.tree_.threshold.tolist(),
            "children_left": tree.tree_.children_left.tolist(),
            "children_right": tree.tree_.children_right.tolist(),
            "value": tree.tree_.value.tolist(),
        }
        trees_data.append(tree_data)

    # Save all components
    model_data = {
        "model_type": "RandomForestClassifier",
        "version": model_version,
        "created_at": datetime.now().isoformat(),
        "sklearn_version": sklearn.__version__ if "sklearn" in dir() else "unknown",
        "feature_names": feature_names,
        "model_params": model_params,
        "scaler_params": scaler_params,
        "original_metadata": metadata,
    }

    # Save main metadata
    metadata_path = spark_model_path / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(model_data, f, indent=2)
    print(f"Saved metadata to {metadata_path}")

    # Save trees data (large file)
    trees_path = spark_model_path / "trees.json"
    with open(trees_path, "w") as f:
        json.dump(trees_data, f)
    print(f"Saved {len(trees_data)} trees to {trees_path}")

    # Also save the original sklearn model for fallback
    sklearn_backup_path = spark_model_path / "sklearn_model.pkl"
    joblib.dump(artifact, sklearn_backup_path)
    print(f"Saved sklearn backup to {sklearn_backup_path}")

    # Create a simple Spark ML pipeline script
    pipeline_script = f'''"""Auto-generated Spark ML model loader.

This script loads the converted model parameters and creates a Spark ML model.
For production use, consider using MLeap for more robust model serialization.

Model version: {model_version}
Original training date: {metadata.get("trained_at", "unknown")}
"""

import json
from pathlib import Path

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.sql import SparkSession


def load_model(model_dir: str) -> PipelineModel:
    """Load the converted model as a Spark ML Pipeline.

    Args:
        model_dir: Directory containing model files

    Returns:
        Spark ML PipelineModel
    """
    model_path = Path(model_dir)

    # Load metadata
    with open(model_path / "metadata.json") as f:
        metadata = json.load(f)

    feature_names = metadata["feature_names"]
    model_params = metadata["model_params"]
    scaler_params = metadata["scaler_params"]

    # Note: This creates a new untrained model with the same hyperparameters.
    # For actual inference with the trained weights, use the sklearn backup
    # with a UDF-based approach, or use MLeap for proper conversion.

    return metadata, feature_names


FEATURE_NAMES = {json.dumps(feature_names)}
MODEL_VERSION = "{model_version}"
'''

    loader_path = spark_model_path / "loader.py"
    with open(loader_path, "w") as f:
        f.write(pipeline_script)
    print(f"Saved loader script to {loader_path}")

    print(f"\nModel exported successfully to {spark_model_path}")
    print(f"Model version: {model_version}")

    return {
        "version": model_version,
        "output_path": str(spark_model_path),
        "feature_count": len(feature_names),
        "n_estimators": model.n_estimators,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Convert sklearn model to Spark ML format"
    )
    parser.add_argument(
        "-i", "--input",
        type=Path,
        default=Path("models/traffic_classifier.pkl"),
        help="Path to sklearn model pickle file"
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=Path("models/traffic_classifier_spark"),
        help="Output directory for Spark ML model"
    )
    parser.add_argument(
        "-v", "--version",
        type=str,
        default=None,
        help="Model version string (default: timestamp)"
    )

    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: Input model not found at {args.input}")
        sys.exit(1)

    result = convert_sklearn_to_spark(args.input, args.output, args.version)
    print(f"\nConversion complete: {result}")


if __name__ == "__main__":
    import sklearn
    main()
