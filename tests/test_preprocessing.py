from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import cap_outliers, clean_dataset, summarize_data_quality


def test_clean_dataset_removes_exact_duplicates(sample_raw_df):
    duped = pd.concat([sample_raw_df, sample_raw_df.iloc[[0]]], ignore_index=True)
    cleaned = clean_dataset(duped)
    assert len(cleaned) == len(sample_raw_df)


def test_clean_dataset_removes_duplicate_customer_ids(sample_raw_df):
    dup_id_row = sample_raw_df.iloc[[0]].copy()
    dup_id_row["monthly_charges"] = 999.0  # different data, same customer_id
    df = pd.concat([sample_raw_df, dup_id_row], ignore_index=True)
    cleaned = clean_dataset(df)
    assert cleaned["customer_id"].is_unique


def test_clean_dataset_drops_rows_with_missing_target(sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[0, "churn"] = np.nan
    cleaned = clean_dataset(df)
    assert len(cleaned) == len(sample_raw_df) - 1


def test_clean_dataset_coerces_numeric_columns(sample_raw_df):
    df = sample_raw_df.copy()
    df["monthly_charges"] = df["monthly_charges"].astype(str)
    cleaned = clean_dataset(df)
    assert pd.api.types.is_numeric_dtype(cleaned["monthly_charges"])


def test_cap_outliers_clips_extreme_values(sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[0, "monthly_charges"] = 1_000_000.0
    capped = cap_outliers(df, columns=["monthly_charges"])
    assert capped["monthly_charges"].max() < 1_000_000.0


def test_cap_outliers_handles_zero_variance_column(sample_raw_df):
    df = sample_raw_df.copy()
    df["monthly_charges"] = 50.0  # zero variance
    # Should not raise even though std == 0
    result = cap_outliers(df, columns=["monthly_charges"])
    assert (result["monthly_charges"] == 50.0).all()


def test_summarize_data_quality_reports_missing_values(sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[0, "total_charges"] = np.nan
    summary = summarize_data_quality(df)
    assert summary["missing_values_by_column"].get("total_charges") == 1
    assert "churn_class_balance" in summary
