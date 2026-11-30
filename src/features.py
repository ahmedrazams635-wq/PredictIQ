"""Feature engineering: the reusable preprocessing pipeline.

Everything here is a scikit-learn transformer, so it is only ever
*fit* on the training split and *applied* (transform only) to the
test split and to live prediction requests — this is what prevents
data leakage. The whole thing is a single ``ColumnTransformer`` that
gets embedded as the first step of each model's ``Pipeline`` in
``src/train.py``, so the fitted pipeline (saved to disk) already
contains the exact imputation/scaling/encoding learned at training
time.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config


def build_preprocessor() -> ColumnTransformer:
    """Build the (unfitted) preprocessing transformer.

    Numerical features: median imputation + standard scaling.
    Categorical features: most-frequent imputation + one-hot encoding.
    """
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, config.NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, config.CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def get_feature_names(fitted_preprocessor: ColumnTransformer) -> list[str]:
    """Return the expanded feature names after one-hot encoding, for explainability."""
    return list(fitted_preprocessor.get_feature_names_out())
