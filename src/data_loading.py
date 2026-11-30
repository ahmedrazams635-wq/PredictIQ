"""Data loading and validation."""

from __future__ import annotations

import logging
import pathlib

import pandas as pd

import config

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {config.TARGET_COLUMN, config.ID_COLUMN, *config.ALL_FEATURES}


class DataValidationError(ValueError):
    """Raised when the raw dataset fails basic structural validation."""


def load_raw_data(path: pathlib.Path | str = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset from disk and validate its structure.

    Raises
    ------
    FileNotFoundError
        If the CSV does not exist at ``path``.
    DataValidationError
        If required columns are missing or the dataset is empty.
    """
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    validate_schema(df)
    logger.info("Loaded %d rows from %s", len(df), path)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Validate that the dataframe has the expected columns and is non-empty."""
    if df.empty:
        raise DataValidationError("Dataset is empty.")

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise DataValidationError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    invalid_targets = set(df[config.TARGET_COLUMN].dropna().unique()) - {"Yes", "No"}
    if invalid_targets:
        raise DataValidationError(
            f"Target column contains unexpected values: {sorted(invalid_targets)}"
        )
