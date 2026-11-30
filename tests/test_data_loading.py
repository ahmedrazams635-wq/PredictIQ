from __future__ import annotations

import pandas as pd
import pytest

from src.data_loading import DataValidationError, load_raw_data, validate_schema


def test_load_raw_data_from_real_file():
    df = load_raw_data()
    assert len(df) > 0
    assert "churn" in df.columns


def test_load_raw_data_missing_file(tmp_path):
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        load_raw_data(missing_path)


def test_validate_schema_rejects_empty_dataframe():
    with pytest.raises(DataValidationError):
        validate_schema(pd.DataFrame())


def test_validate_schema_rejects_missing_columns(sample_raw_df):
    broken = sample_raw_df.drop(columns=["tenure_months"])
    with pytest.raises(DataValidationError):
        validate_schema(broken)


def test_validate_schema_rejects_invalid_target_values(sample_raw_df):
    broken = sample_raw_df.copy()
    broken.loc[0, "churn"] = "Maybe"
    with pytest.raises(DataValidationError):
        validate_schema(broken)


def test_validate_schema_accepts_well_formed_data(sample_raw_df):
    validate_schema(sample_raw_df)  # should not raise
