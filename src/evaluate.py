"""Model evaluation: metrics, confusion matrix, feature importance, error analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Compute the standard classification metrics for a binary target.

    ROC-AUC is only computed when probability estimates are available
    (``y_proba`` is not None), since not every model exposes them.
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        except ValueError:
            metrics["roc_auc"] = None
    else:
        metrics["roc_auc"] = None

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics["confusion_matrix"] = cm.tolist()
    return metrics


def get_feature_importance(fitted_pipeline, top_n: int = 15) -> list[dict]:
    """Extract feature importance (tree-based) or coefficients (linear) from a
    fitted pipeline, mapped back to the expanded (one-hot) feature names.

    Returns an empty list if the model exposes neither.
    """
    model = fitted_pipeline.named_steps["model"]
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).ravel()
    else:
        return []

    order = np.argsort(importances)[::-1][:top_n]
    return [
        {"feature": feature_names[i], "importance": float(importances[i])} for i in order
    ]


def analyze_errors(X_test: pd.DataFrame, y_test, y_pred, top_n: int = 10) -> dict:
    """Return sample false positives and false negatives for qualitative review."""
    df = X_test.copy()
    df["actual"] = np.asarray(y_test)
    df["predicted"] = np.asarray(y_pred)

    false_positives = df[(df["actual"] == 0) & (df["predicted"] == 1)].head(top_n)
    false_negatives = df[(df["actual"] == 1) & (df["predicted"] == 0)].head(top_n)

    return {
        "n_false_positives": int(((df["actual"] == 0) & (df["predicted"] == 1)).sum()),
        "n_false_negatives": int(((df["actual"] == 1) & (df["predicted"] == 0)).sum()),
        "sample_false_positives": false_positives.to_dict(orient="records"),
        "sample_false_negatives": false_negatives.to_dict(orient="records"),
    }
