"""Model training, comparison, tuning and selection."""

from __future__ import annotations

import logging
import time

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

import config
from src.evaluate import compute_metrics
from src.features import build_preprocessor

logger = logging.getLogger(__name__)


def split_data(df: pd.DataFrame):
    """Stratified train/test split on the target, using the configured seed."""
    X = df[config.ALL_FEATURES]
    y = (df[config.TARGET_COLUMN] == config.POSITIVE_LABEL).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def _candidate_models() -> dict[str, tuple[object, dict]]:
    """Return {name: (estimator, param_grid)} for every model to compare.

    Each estimator uses class_weight="balanced" to address the class
    imbalance in the target (churn is the minority class) without
    needing an external resampling library.
    """
    return {
        "logistic_regression": (
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=config.RANDOM_SEED,
            ),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "random_forest": (
            RandomForestClassifier(
                class_weight="balanced",
                random_state=config.RANDOM_SEED,
            ),
            {
                "model__n_estimators": [150, 300],
                "model__max_depth": [None, 8],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=config.RANDOM_SEED),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
        "svm_rbf": (
            SVC(
                probability=True,
                class_weight="balanced",
                random_state=config.RANDOM_SEED,
            ),
            {"model__C": [1.0, 5.0], "model__gamma": ["scale"]},
        ),
    }


def train_and_compare(X_train, y_train, X_test, y_test, cv_folds: int = 5) -> dict:
    """Train every candidate model with grid-search cross-validation, evaluate
    each on the held-out test set, and return a comparison dict.

    Returns
    -------
    dict with keys:
        "results": {model_name: {"metrics": {...}, "best_params": {...}, "cv_f1_mean": float}}
        "fitted_pipelines": {model_name: fitted sklearn Pipeline}
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.RANDOM_SEED)

    results = {}
    fitted_pipelines = {}

    for name, (estimator, param_grid) in _candidate_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )

        start = time.time()
        search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        elapsed = time.time() - start

        best_pipeline = search.best_estimator_
        y_pred = best_pipeline.predict(X_test)
        y_proba = (
            best_pipeline.predict_proba(X_test)[:, 1]
            if hasattr(best_pipeline, "predict_proba")
            else None
        )

        metrics = compute_metrics(y_test, y_pred, y_proba)

        results[name] = {
            "metrics": metrics,
            "best_params": search.best_params_,
            "cv_f1_mean": float(search.best_score_),
            "train_time_seconds": round(elapsed, 2),
        }
        fitted_pipelines[name] = best_pipeline
        logger.info(
            "%s: cv_f1=%.4f test_f1=%.4f (%.1fs)",
            name,
            search.best_score_,
            metrics["f1"],
            elapsed,
        )

    return {"results": results, "fitted_pipelines": fitted_pipelines}


def select_best_model(results: dict) -> str:
    """Select the model with the highest test F1-score (not accuracy alone)."""
    return max(results, key=lambda name: results[name]["metrics"][config.SELECTION_METRIC])
