#!/usr/bin/env python3
"""Model Training Script for Network Traffic Classification.

Trains a Random Forest classifier with feature scaling, class imbalance handling,
and comprehensive metrics. Saves a single artifact containing model, scaler,
feature names, and metadata.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler

from .config import load_config
from .constants import LABEL_NAMES


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load and prepare dataset.

    Args:
        path: Path to CSV file

    Returns:
        Tuple of (features DataFrame, labels Series, feature names list)
    """
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} samples with {len(df.columns)} columns")

    # Separate features and labels
    X = df.drop('label', axis=1)
    y = df['label']

    feature_names = list(X.columns)
    print(f"Features: {len(feature_names)}")

    # Handle NaN/inf values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)

    return X, y, feature_names


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    output_path: Path,
    n_estimators_range: list[int] | None = None,
    cv_folds: int = 5,
) -> dict:
    """Train and evaluate the model.

    Args:
        X: Feature DataFrame
        y: Label Series
        feature_names: List of feature names
        output_path: Path to save model artifact
        n_estimators_range: List of n_estimators values to try
        cv_folds: Number of cross-validation folds

    Returns:
        Dictionary containing training results and metrics
    """
    if n_estimators_range is None:
        n_estimators_range = [50, 100, 200]

    # Train/test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # Feature scaling
    print("\nFitting feature scaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # GridSearchCV for hyperparameter tuning
    print("\nPerforming GridSearchCV for hyperparameter tuning...")

    param_grid = {
        'n_estimators': n_estimators_range,
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    rf = RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'  # Handle class imbalance
    )

    # Stratified K-Fold
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=cv,
        scoring='f1_weighted',
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train_scaled, y_train)

    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")

    best_model = grid_search.best_estimator_

    # Cross-validation scores
    print(f"\nPerforming {cv_folds}-Fold Cross-Validation...")
    cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=cv, scoring='accuracy')
    print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # Evaluate on test set
    print("\nEvaluating on test set...")
    y_pred = best_model.predict(X_test_scaled)
    y_pred_proba = best_model.predict_proba(X_test_scaled)

    # Classification metrics
    print("\nClassification Report:")
    report = classification_report(y_test, y_pred, target_names=list(LABEL_NAMES.values()))
    print(report)

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # Precision, Recall, F1
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='weighted'
    )

    # ROC-AUC (one-vs-rest for multiclass)
    try:
        roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')
        print(f"\nROC-AUC (weighted): {roc_auc:.4f}")
    except ValueError as e:
        print(f"\nROC-AUC calculation failed: {e}")
        roc_auc = None

    # Feature importance
    print("\nTop 15 Most Important Features:")
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    feature_importance = {}
    for i in range(min(15, len(feature_names))):
        idx = indices[i]
        print(f"  {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
        feature_importance[feature_names[idx]] = float(importances[idx])

    # Prepare metrics
    metrics = {
        'accuracy': float(cv_scores.mean()),
        'accuracy_std': float(cv_scores.std()),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc) if roc_auc else None,
        'cv_score': float(grid_search.best_score_),
    }

    # Create model artifact
    artifact = {
        'model': best_model,
        'scaler': scaler,
        'feature_names': feature_names,
        'label_map': LABEL_NAMES,
        'metadata': {
            'trained_at': datetime.now().isoformat(),
            'metrics': metrics,
            'hyperparameters': grid_search.best_params_,
            'training_samples': len(X_train),
            'test_samples': len(X_test),
            'cv_folds': cv_folds,
            'feature_importance': feature_importance,
        }
    }

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save artifact
    joblib.dump(artifact, output_path)
    print(f"\nModel artifact saved to: {output_path}")

    # Also save versioned copy with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    versioned_path = output_path.with_stem(f"{output_path.stem}_{timestamp}")
    joblib.dump(artifact, versioned_path)
    print(f"Versioned copy saved to: {versioned_path}")

    return {
        'metrics': metrics,
        'best_params': grid_search.best_params_,
        'artifact_path': str(output_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train network traffic classification model"
    )
    parser.add_argument(
        '-i', '--input',
        type=Path,
        default=Path('training_data.csv'),
        help='Input CSV file path (default: training_data.csv)'
    )
    parser.add_argument(
        '-o', '--output',
        type=Path,
        default=Path('models/traffic_classifier.pkl'),
        help='Output model path (default: models/traffic_classifier.pkl)'
    )
    parser.add_argument(
        '--cv-folds',
        type=int,
        default=5,
        help='Number of cross-validation folds (default: 5)'
    )
    parser.add_argument(
        '--n-estimators',
        type=int,
        nargs='+',
        default=[50, 100, 200],
        help='List of n_estimators values to try (default: 50 100 200)'
    )
    parser.add_argument(
        '--config',
        type=Path,
        help='Path to configuration file'
    )

    args = parser.parse_args()

    # Load config
    config = load_config(str(args.config) if args.config else None)

    # Use config defaults if not specified
    input_path = args.input
    if input_path == Path('training_data.csv') and config.training_data_path:
        input_path = Path(config.training_data_path)

    output_path = args.output
    if output_path == Path('models/traffic_classifier.pkl') and config.model_path:
        output_path = Path(config.model_path)

    # Check input file exists
    if not input_path.exists():
        print(f"Error: {input_path} not found. Run dataset_generator.py first.")
        sys.exit(1)

    print(f"Loading dataset from {input_path}...")

    X, y, feature_names = load_dataset(input_path)

    results = train_model(
        X, y, feature_names, output_path,
        n_estimators_range=args.n_estimators,
        cv_folds=args.cv_folds
    )

    print("\nTraining complete!")
    print(f"Final metrics: {results['metrics']}")


if __name__ == "__main__":
    main()
