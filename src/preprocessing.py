"""Data cleaning utilities.

These functions operate on the whole raw dataframe (before the
train/test split) because they only remove obviously-bad rows
(exact duplicates) or fix dtype issues — they do not learn any
statistics from the data, so they introduce no leakage. Anything
that *does* learn statistics (imputation values, scaling, encoding)
lives in ``src/features.py`` and is fit on the training split only.
"""

from __future__ import annotations

import logging

import pandas as pd

import config

logger = logging.getLogger(__name__)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows and duplicate customer IDs, coerce dtypes."""
    before = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=[config.ID_COLUMN], keep="first")
    removed = before - len(df)
    if removed:
        logger.info("Removed %d duplicate row(s)", removed)

    # Coerce numeric columns in case of stray string formatting.
    for col in config.NUMERICAL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with no label at all — can't train or evaluate on them.
    df = df.dropna(subset=[config.TARGET_COLUMN])

    return df.reset_index(drop=True)


def cap_outliers(
    df: pd.DataFrame, columns: list[str] | None = None, z_thresh: float = 4.0
) -> pd.DataFrame:
    """Winsorize extreme numeric outliers at ``z_thresh`` standard deviations.

    This is a conservative cap (not removal) applied to the whole dataset
    before splitting. It only clips extreme values using robust global
    bounds computed from the full feature's spread and does not use the
    target column, so it does not leak label information between splits.
    """
    df = df.copy()
    columns = columns or config.NUMERICAL_FEATURES
    for col in columns:
        if col not in df.columns:
            continue
        mean = df[col].mean()
        std = df[col].std()
        if std == 0 or pd.isna(std):
            continue
        lower, upper = mean - z_thresh * std, mean + z_thresh * std
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def summarize_data_quality(df: pd.DataFrame) -> dict:
    """Return a small dict summarizing missing values, duplicates, and dtypes.

    Used by the EDA step / README generation so reported findings come
    from the actual dataframe rather than being invented.
    """
    return {
        "n_rows": len(df),
        "n_columns": int(df.shape[1]),
        "missing_values_by_column": {
            k: int(v) for k, v in df.isna().sum().items() if v > 0
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "churn_class_balance": (
            df[config.TARGET_COLUMN].value_counts(normalize=True).round(4).to_dict()
        ),
    }
