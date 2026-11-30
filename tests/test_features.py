from __future__ import annotations

import numpy as np

import config
from src.features import build_preprocessor, get_feature_names


def test_preprocessor_fits_and_transforms(sample_raw_df):
    X = sample_raw_df[config.ALL_FEATURES]
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(X)
    # One-hot expansion means more columns out than numeric+categorical in.
    assert transformed.shape[1] >= len(config.NUMERICAL_FEATURES)


def test_preprocessor_handles_missing_values(sample_raw_df):
    X = sample_raw_df[config.ALL_FEATURES].copy()
    X.loc[0, "monthly_charges"] = np.nan
    X.loc[1, "contract_type"] = np.nan
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)
    dense = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    assert not np.isnan(dense).any()


def test_preprocessor_handles_unseen_category_at_transform_time(sample_raw_df):
    X = sample_raw_df[config.ALL_FEATURES]
    preprocessor = build_preprocessor()
    preprocessor.fit(X)

    unseen = X.iloc[[0]].copy()
    unseen["contract_type"] = "Some Brand New Plan"
    # handle_unknown="ignore" means this must not raise.
    preprocessor.transform(unseen)


def test_get_feature_names_returns_expanded_names(sample_raw_df):
    X = sample_raw_df[config.ALL_FEATURES]
    preprocessor = build_preprocessor()
    preprocessor.fit(X)
    names = get_feature_names(preprocessor)
    assert len(names) > 0
    assert any("contract_type" in n for n in names)
