from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """A tiny, hand-built dataframe matching the raw dataset's schema."""
    rows = []
    for i in range(20):
        rows.append(
            {
                "customer_id": f"CUST-{i}",
                "tenure_months": 1 + i,
                "contract_type": "Month-to-month" if i % 2 == 0 else "Two year",
                "internet_service": "Fiber optic" if i % 3 == 0 else "DSL",
                "payment_method": "Electronic check",
                "paperless_billing": "Yes" if i % 2 == 0 else "No",
                "senior_citizen": i % 2,
                "partner": "Yes" if i % 4 == 0 else "No",
                "dependents": "No",
                "tech_support": "No" if i % 2 == 0 else "Yes",
                "online_security": "No",
                "streaming_tv": "Yes" if i % 5 == 0 else "No",
                "monthly_charges": 50.0 + i,
                "total_charges": 500.0 + i * 10,
                "num_support_calls": i % 6,
                "avg_monthly_gb_usage": 10.0 + i,
                "churn": "Yes" if i % 3 == 0 else "No",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def sample_record() -> dict:
    """A single valid customer record for prediction tests."""
    return {
        "tenure_months": 4,
        "contract_type": "Month-to-month",
        "internet_service": "Fiber optic",
        "payment_method": "Electronic check",
        "paperless_billing": "Yes",
        "senior_citizen": 0,
        "partner": "No",
        "dependents": "No",
        "tech_support": "No",
        "online_security": "No",
        "streaming_tv": "Yes",
        "monthly_charges": 85.70,
        "total_charges": 420.50,
        "num_support_calls": 4,
        "avg_monthly_gb_usage": 22.5,
    }
