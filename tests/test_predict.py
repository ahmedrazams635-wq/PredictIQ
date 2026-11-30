from __future__ import annotations

import json

import joblib
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from src.features import build_preprocessor
from src.predict import (
    ModelNotAvailableError,
    load_model,
    predict_batch,
    predict_one,
    record_to_dataframe,
)


@pytest.fixture
def trained_pipeline_files(tmp_path, sample_raw_df):
    """Train a tiny real pipeline and save it + metadata, mimicking train.py's
    artifact-saving step, so predict.py can be tested against a real
    (not mocked) fitted model.
    """
    X = sample_raw_df[config.ALL_FEATURES]
    y = (sample_raw_df[config.TARGET_COLUMN] == "Yes").astype(int)

    pipeline = Pipeline(
        steps=[("preprocessor", build_preprocessor()), ("model", LogisticRegression(max_iter=1000))]
    )
    pipeline.fit(X, y)

    pipeline_path = tmp_path / "pipeline.joblib"
    metadata_path = tmp_path / "metadata.json"
    joblib.dump(pipeline, pipeline_path)
    with open(metadata_path, "w") as f:
        json.dump({"selected_model": "logistic_regression", "metrics": {"f1": 0.5}}, f)

    return pipeline_path, metadata_path


def test_record_to_dataframe_has_expected_columns(sample_record):
    df = record_to_dataframe(sample_record)
    assert list(df.columns) == config.ALL_FEATURES
    assert len(df) == 1


def test_record_to_dataframe_fills_missing_fields_with_none():
    df = record_to_dataframe({"tenure_months": 5})
    assert df.loc[0, "tenure_months"] == 5
    assert df.loc[0, "contract_type"] is None


def test_load_model_raises_when_artifact_missing(tmp_path):
    with pytest.raises(ModelNotAvailableError):
        load_model(tmp_path / "nope.joblib", tmp_path / "nope.json")


def test_load_model_succeeds_with_real_artifact(trained_pipeline_files):
    pipeline_path, metadata_path = trained_pipeline_files
    loaded = load_model(pipeline_path, metadata_path)
    assert loaded.pipeline is not None
    assert loaded.metadata["selected_model"] == "logistic_regression"


def test_predict_one_returns_expected_keys(trained_pipeline_files, sample_record):
    pipeline_path, metadata_path = trained_pipeline_files
    loaded = load_model(pipeline_path, metadata_path)
    result = predict_one(loaded, sample_record)
    assert set(result.keys()) == {"prediction", "predicted_label", "churn_probability"}
    assert result["prediction"] in (0, 1)
    assert result["predicted_label"] in ("Yes", "No")
    assert 0.0 <= result["churn_probability"] <= 1.0


def test_predict_batch_returns_one_result_per_record(trained_pipeline_files, sample_record):
    pipeline_path, metadata_path = trained_pipeline_files
    loaded = load_model(pipeline_path, metadata_path)
    results = predict_batch(loaded, [sample_record, sample_record, sample_record])
    assert len(results) == 3


def test_predict_one_handles_missing_optional_fields_gracefully(
    trained_pipeline_files, sample_record
):
    pipeline_path, metadata_path = trained_pipeline_files
    loaded = load_model(pipeline_path, metadata_path)
    incomplete = dict(sample_record)
    del incomplete["online_security"]  # imputer should fill this at transform time
    result = predict_one(loaded, incomplete)
    assert result["prediction"] in (0, 1)
