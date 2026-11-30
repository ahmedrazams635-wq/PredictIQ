from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from src.features import build_preprocessor
from src.preprocessing import clean_dataset
from src.train import select_best_model, split_data


def _balanced_df(n=120):
    """A larger synthetic dataframe with an actual learnable signal, for
    exercising split/train logic without the cost of the full grid search.
    """
    rng = np.random.default_rng(0)
    tenure = rng.integers(0, 72, size=n)
    monthly_charges = rng.normal(70, 15, size=n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n)
    # Churn correlates with low tenure and month-to-month contracts.
    churn_prob = 1 / (1 + np.exp(-(1.5 - 0.05 * tenure + (contract == "Month-to-month") * 1.0)))
    churn = (rng.random(n) < churn_prob).astype(int)

    return pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(n)],
            "tenure_months": tenure,
            "contract_type": contract,
            "internet_service": rng.choice(["DSL", "Fiber optic", "No"], size=n),
            "payment_method": rng.choice(["Electronic check", "Mailed check"], size=n),
            "paperless_billing": rng.choice(["Yes", "No"], size=n),
            "senior_citizen": rng.choice([0, 1], size=n),
            "partner": rng.choice(["Yes", "No"], size=n),
            "dependents": rng.choice(["Yes", "No"], size=n),
            "tech_support": rng.choice(["Yes", "No"], size=n),
            "online_security": rng.choice(["Yes", "No"], size=n),
            "streaming_tv": rng.choice(["Yes", "No"], size=n),
            "monthly_charges": monthly_charges,
            "total_charges": monthly_charges * np.maximum(tenure, 1),
            "num_support_calls": rng.integers(0, 8, size=n),
            "avg_monthly_gb_usage": rng.normal(12, 4, size=n),
            "churn": np.where(churn == 1, "Yes", "No"),
        }
    )


def test_split_data_is_stratified_and_sized():
    df = _balanced_df()
    X_train, X_test, y_train, y_test = split_data(df)
    assert len(X_train) + len(X_test) == len(df)
    assert abs(len(X_test) / len(df) - config.TEST_SIZE) < 0.05
    # Stratification: both splits should contain both classes.
    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}


def test_split_data_uses_fixed_seed_reproducibly():
    df = _balanced_df()
    split1 = split_data(df)
    split2 = split_data(df)
    pd.testing.assert_frame_equal(split1[0], split2[0])


def test_single_pipeline_trains_and_predicts_above_chance():
    """A lighter-weight sanity check than the full GridSearchCV comparison:
    a single pipeline on the same preprocessor must fit without error and
    beat a trivial 50/50 classifier on held-out data by a reasonable margin.
    """
    df = clean_dataset(_balanced_df(n=300))
    X_train, X_test, y_train, y_test = split_data(df)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, random_state=config.RANDOM_SEED)),
        ]
    )
    pipeline.fit(X_train, y_train)
    accuracy = pipeline.score(X_test, y_test)
    assert accuracy > 0.55


def test_select_best_model_picks_highest_f1():
    fake_results = {
        "model_a": {"metrics": {"f1": 0.70}},
        "model_b": {"metrics": {"f1": 0.85}},
        "model_c": {"metrics": {"f1": 0.60}},
    }
    assert select_best_model(fake_results) == "model_b"
