from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from src.evaluate import analyze_errors, compute_metrics, get_feature_importance
from src.features import build_preprocessor


def test_compute_metrics_perfect_predictions():
    y_true = [0, 1, 0, 1]
    y_pred = [0, 1, 0, 1]
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_compute_metrics_includes_confusion_matrix():
    y_true = [0, 1, 1, 0]
    y_pred = [0, 0, 1, 0]
    metrics = compute_metrics(y_true, y_pred)
    cm = np.array(metrics["confusion_matrix"])
    assert cm.shape == (2, 2)
    assert cm.sum() == 4


def test_compute_metrics_roc_auc_requires_probabilities():
    y_true = [0, 1, 0, 1]
    y_pred = [0, 1, 1, 1]
    without_proba = compute_metrics(y_true, y_pred, y_proba=None)
    assert without_proba["roc_auc"] is None

    with_proba = compute_metrics(y_true, y_pred, y_proba=[0.1, 0.8, 0.6, 0.9])
    assert with_proba["roc_auc"] is not None


def test_compute_metrics_handles_zero_division_gracefully():
    y_true = [0, 0, 0, 0]
    y_pred = [0, 0, 0, 0]
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0


def test_get_feature_importance_for_linear_model(sample_raw_df):
    X = sample_raw_df[config.ALL_FEATURES]
    y = (sample_raw_df[config.TARGET_COLUMN] == "Yes").astype(int)

    pipeline = Pipeline(
        steps=[("preprocessor", build_preprocessor()), ("model", LogisticRegression(max_iter=1000))]
    )
    pipeline.fit(X, y)
    importance = get_feature_importance(pipeline, top_n=5)
    assert len(importance) <= 5
    assert all("feature" in item and "importance" in item for item in importance)


def test_analyze_errors_counts_false_positives_and_negatives():
    X_test = pd.DataFrame({"tenure_months": [1, 2, 3, 4]})
    y_test = [0, 1, 0, 1]
    y_pred = [1, 0, 0, 1]  # row0: FP, row1: FN, row2: TN, row3: TP
    analysis = analyze_errors(X_test, y_test, y_pred)
    assert analysis["n_false_positives"] == 1
    assert analysis["n_false_negatives"] == 1
