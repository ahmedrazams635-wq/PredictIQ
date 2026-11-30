#!/usr/bin/env python3
"""End-to-end training entry point for PredictIQ.

Usage:
    python train.py

Loads the raw dataset, cleans it, runs the model comparison + tuning,
selects the best model by F1-score, saves the full fitted pipeline
(preprocessing + model) plus metadata, writes the evaluation report,
and generates EDA/evaluation plots into reports/.
"""

from __future__ import annotations

import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.data_loading import load_raw_data
from src.evaluate import analyze_errors, get_feature_importance
from src.preprocessing import cap_outliers, clean_dataset, summarize_data_quality
from src.train import select_best_model, split_data, train_and_compare

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train")


def run_eda(df: pd.DataFrame) -> dict:
    """Generate exploratory plots and return a data-quality summary dict."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = summarize_data_quality(df)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    df[config.TARGET_COLUMN].value_counts().plot(
        kind="bar", ax=axes[0], color=["#4C72B0", "#DD8452"]
    )
    axes[0].set_title("Churn class balance")
    axes[0].set_xlabel("Churn")
    axes[0].set_ylabel("Count")

    df.boxplot(column="monthly_charges", by=config.TARGET_COLUMN, ax=axes[1])
    axes[1].set_title("Monthly charges by churn")
    plt.suptitle("")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "eda_overview.png", dpi=120)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(6, 4.5))
    df["tenure_months"].hist(bins=30, ax=ax2, color="#55A868")
    ax2.set_title("Tenure (months) distribution")
    ax2.set_xlabel("Tenure months")
    ax2.set_ylabel("Count")
    fig2.tight_layout()
    fig2.savefig(config.REPORTS_DIR / "tenure_distribution.png", dpi=120)
    plt.close(fig2)

    with open(config.REPORTS_DIR / "data_quality_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def plot_model_comparison(results: dict) -> None:
    names = list(results.keys())
    f1_scores = [results[n]["metrics"]["f1"] for n in names]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(names, f1_scores, color="#4C72B0")
    ax.set_title("Model comparison (test F1-score)")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "model_comparison.png", dpi=120)
    plt.close(fig)


def plot_confusion_matrix(cm: list[list[int]], model_name: str) -> None:
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No churn", "Churn"])
    ax.set_yticklabels(["No churn", "Churn"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix — {model_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "confusion_matrix_best_model.png", dpi=120)
    plt.close(fig)


def main() -> None:
    logger.info("Loading raw data...")
    raw_df = load_raw_data()

    logger.info("Cleaning data...")
    df = clean_dataset(raw_df)
    df = cap_outliers(df)

    logger.info("Running EDA...")
    data_quality = run_eda(df)
    logger.info("Data quality summary: %s", data_quality)

    logger.info("Splitting data (test_size=%s, seed=%s)...", config.TEST_SIZE, config.RANDOM_SEED)
    X_train, X_test, y_train, y_test = split_data(df)
    logger.info("Train size=%d, test size=%d", len(X_train), len(X_test))

    logger.info("Training and comparing models (this may take a minute)...")
    comparison = train_and_compare(X_train, y_train, X_test, y_test)
    results = comparison["results"]
    fitted_pipelines = comparison["fitted_pipelines"]

    best_name = select_best_model(results)
    best_pipeline = fitted_pipelines[best_name]
    best_metrics = results[best_name]["metrics"]
    logger.info("Selected model: %s (test F1=%.4f)", best_name, best_metrics["f1"])

    plot_model_comparison(results)
    plot_confusion_matrix(best_metrics["confusion_matrix"], best_name)

    feature_importance = get_feature_importance(best_pipeline)
    y_pred_best = best_pipeline.predict(X_test)
    error_analysis = analyze_errors(X_test, y_test, y_pred_best)

    # --- Save model pipeline + metadata ---
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, config.MODEL_PIPELINE_PATH)

    metadata = {
        "selected_model": best_name,
        "selection_metric": config.SELECTION_METRIC,
        "best_params": results[best_name]["best_params"],
        "cv_f1_mean": results[best_name]["cv_f1_mean"],
        "metrics": best_metrics,
        "feature_importance": feature_importance,
        "features": config.ALL_FEATURES,
        "random_seed": config.RANDOM_SEED,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    with open(config.MODEL_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    # --- Save full evaluation report ---
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    evaluation_report = {
        "data_quality": data_quality,
        "model_comparison": {
            name: {
                "metrics": r["metrics"],
                "best_params": r["best_params"],
                "cv_f1_mean": r["cv_f1_mean"],
                "train_time_seconds": r["train_time_seconds"],
            }
            for name, r in results.items()
        },
        "selected_model": best_name,
        "feature_importance": feature_importance,
        "error_analysis": {
            "n_false_positives": error_analysis["n_false_positives"],
            "n_false_negatives": error_analysis["n_false_negatives"],
        },
    }
    with open(config.EVALUATION_REPORT_PATH, "w") as f:
        json.dump(evaluation_report, f, indent=2)

    logger.info("Saved model pipeline to %s", config.MODEL_PIPELINE_PATH)
    logger.info("Saved evaluation report to %s", config.EVALUATION_REPORT_PATH)
    logger.info("Done.")


if __name__ == "__main__":
    main()
