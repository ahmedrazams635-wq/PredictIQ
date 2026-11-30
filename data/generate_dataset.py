"""
Dataset generator for PredictIQ.

No internet access was available while building this project, so a real
public dataset (e.g. the IBM Telco Customer Churn dataset on Kaggle) could
not be downloaded. Instead this script generates a synthetic but
realistic telecom customer-churn dataset with the same structure, column
set and feature relationships that a real churn dataset of this kind
would have.

Design goals:
- Mixed numerical and categorical features, like real CRM/billing data.
- Deliberate missing values, duplicate rows and a couple of outliers,
  so the EDA / cleaning step in the pipeline has real work to do.
- Churn label generated from a logistic function of several underlying
  features plus noise, so the signal is realistic (not trivially
  separable, not pure noise) and models can be meaningfully compared.
- Reproducible: fixed random seed.

Run directly: `python generate_dataset.py` (writes customer_churn.csv
next to this file).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 4000


def generate(n_samples: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{100000 + i}" for i in range(n_samples)]

    tenure_months = rng.integers(0, 73, size=n_samples)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n_samples, p=[0.35, 0.45, 0.20]
    )
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_samples,
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_samples, p=[0.6, 0.4])
    senior_citizen = rng.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_samples, p=[0.3, 0.7])
    tech_support = rng.choice(["Yes", "No"], size=n_samples, p=[0.4, 0.6])
    online_security = rng.choice(["Yes", "No"], size=n_samples, p=[0.42, 0.58])
    streaming_tv = rng.choice(["Yes", "No"], size=n_samples, p=[0.45, 0.55])

    base_charge = rng.normal(65, 20, size=n_samples)
    internet_bonus = np.where(
        internet_service == "Fiber optic", 25, np.where(internet_service == "DSL", 10, 0)
    )
    monthly_charges = np.clip(base_charge + internet_bonus, 18, 140)

    num_support_calls = rng.poisson(1.5, size=n_samples)
    # a few customers with unusually extreme support-call counts (outliers)
    outlier_idx = rng.choice(n_samples, size=max(3, n_samples // 400), replace=False)
    num_support_calls[outlier_idx] = rng.integers(15, 25, size=len(outlier_idx))

    avg_monthly_gb = np.clip(rng.normal(12, 6, size=n_samples), 0, None)

    total_charges = monthly_charges * np.maximum(tenure_months, 1) + rng.normal(
        0, 50, size=n_samples
    )
    total_charges = np.clip(total_charges, 0, None)

    # --- Build churn probability from a logistic combination of signals ---
    contract_weight = np.select(
        [contract_type == "Month-to-month", contract_type == "One year"],
        [1.0, 0.3],
        default=0.05,
    )
    fiber_weight = np.where(internet_service == "Fiber optic", 0.5, 0.0)
    support_weight = np.where(tech_support == "No", 0.35, -0.15)
    security_weight = np.where(online_security == "No", 0.25, -0.1)
    paperless_weight = np.where(paperless_billing == "Yes", 0.15, -0.05)
    echeck_weight = np.where(payment_method == "Electronic check", 0.3, -0.05)

    tenure_z = (tenure_months - tenure_months.mean()) / tenure_months.std()
    charges_z = (monthly_charges - monthly_charges.mean()) / monthly_charges.std()
    calls_z = (num_support_calls - num_support_calls.mean()) / (
        num_support_calls.std() + 1e-6
    )

    logit = (
        -2.3
        + contract_weight
        + fiber_weight
        + support_weight
        + security_weight
        + paperless_weight
        + echeck_weight
        - 0.9 * tenure_z
        + 0.35 * charges_z
        + 0.45 * calls_z
        + rng.normal(0, 0.5, size=n_samples)  # irreducible noise
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n_samples) < churn_prob).astype(int)
    churn_label = np.where(churn == 1, "Yes", "No")

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "paperless_billing": paperless_billing,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tech_support": tech_support,
            "online_security": online_security,
            "streaming_tv": streaming_tv,
            "monthly_charges": np.round(monthly_charges, 2),
            "total_charges": np.round(total_charges, 2),
            "num_support_calls": num_support_calls,
            "avg_monthly_gb_usage": np.round(avg_monthly_gb, 2),
            "churn": churn_label,
        }
    )

    # --- Inject realistic data-quality issues ---
    # Missing values in a few columns (MCAR-style for simplicity).
    for col, frac in [
        ("total_charges", 0.02),
        ("avg_monthly_gb_usage", 0.03),
        ("payment_method", 0.01),
        ("tech_support", 0.015),
    ]:
        missing_idx = rng.choice(n_samples, size=int(n_samples * frac), replace=False)
        df.loc[missing_idx, col] = np.nan

    # Duplicate a handful of rows verbatim.
    dup_rows = df.sample(n=max(5, n_samples // 200), random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Shuffle so duplicates/outliers aren't trivially at the tail.
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return df


if __name__ == "__main__":
    import pathlib

    out_path = pathlib.Path(__file__).parent / "customer_churn.csv"
    dataset = generate()
    dataset.to_csv(out_path, index=False)
    print(f"Wrote {len(dataset)} rows to {out_path}")
    print(dataset["churn"].value_counts(normalize=True))
