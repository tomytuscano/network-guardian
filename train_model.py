#!/usr/bin/env python3
"""
Model Training Script for Network Traffic Classification

Trains a Random Forest classifier using GridSearchCV for hyperparameter tuning
and K-Fold Cross-Validation for robust evaluation.
"""

import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

# Label mapping (must match dataset_generator.py)
LABEL_MAP = {0: "Normal", 1: "VPN", 2: "Proxy", 3: "Torrent"}


def main():
    # Load dataset
    input_file = "training_data.csv"
    print(f"Loading dataset from {input_file}...")

    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"Error: {input_file} not found. Run dataset_generator.py first.")
        return

    print(f"  Loaded {len(df)} samples with {len(df.columns)} columns")

    # Separate features and labels
    X = df.drop('label', axis=1)
    y = df['label']

    feature_names = list(X.columns)
    print(f"  Features: {len(feature_names)}")

    # Handle any remaining NaN/inf values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # GridSearchCV for hyperparameter tuning
    print("\nPerforming GridSearchCV for hyperparameter tuning...")

    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    rf = RandomForestClassifier(random_state=42, n_jobs=-1)

    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=5,  # 5-Fold Cross-Validation
        scoring='f1_weighted',
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")

    # Get best model
    best_model = grid_search.best_estimator_

    # Cross-validation on full training set
    print("\nPerforming 5-Fold Cross-Validation...")
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"  CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # Evaluate on test set
    print("\nEvaluating on test set...")
    y_pred = best_model.predict(X_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=list(LABEL_MAP.values())))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # Feature importance analysis
    print("\nTop 15 Most Important Features:")
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    for i in range(min(15, len(feature_names))):
        idx = indices[i]
        print(f"  {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")

    # Save model and feature names
    model_file = "best_traffic_model.pkl"
    features_file = "feature_names.pkl"

    joblib.dump(best_model, model_file)
    joblib.dump(feature_names, features_file)

    print(f"\nModel saved to: {model_file}")
    print(f"Feature names saved to: {features_file}")
    print("\nTraining complete! Run network_guardian.py to start live detection.")


if __name__ == "__main__":
    main()
