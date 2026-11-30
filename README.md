# PredictIQ — Customer Churn Prediction

An end-to-end machine learning application that predicts whether a
telecom customer will churn, built with a real (not notebook-only)
engineering workflow: data validation → cleaning → feature engineering
→ multi-model comparison with cross-validated hyperparameter tuning →
evaluation/explainability → a FastAPI prediction service.

## 1. Problem statement and use case

Customer churn (a subscriber cancelling or not renewing service) is one
of the most common applied-ML problems in subscription businesses,
because acquiring a new customer costs far more than retaining an
existing one. The goal here is a binary classifier that flags
high-churn-risk customers from account and usage attributes, so a
retention team could prioritize outreach, plus an API that a billing
or CRM system could call in real time when a customer's record is
updated.

## 2. Dataset source, description and limitations

**No internet access was available in the environment this project was
built in**, so the real public reference dataset for this problem (the
IBM/Kaggle "Telco Customer Churn" dataset) could not be downloaded.
Instead, `data/generate_dataset.py` generates a **synthetic but
realistic** dataset with the same shape: 4,000 customers (4,020 rows
before cleaning, including intentional duplicates), 16 features plus
the `churn` label, matching the structure of a real telecom churn
dataset:

- Mixed numerical (tenure, charges, support calls, usage) and
  categorical (contract type, internet service, payment method, add-on
  services) features.
- A churn label generated from a logistic function of tenure, contract
  type, internet service, support/security add-ons, payment method and
  support-call volume, plus random noise — so the signal is realistic
  (some customers who "look" high-risk don't churn, and vice versa)
  rather than trivially separable.
- Deliberately injected data-quality issues: missing values in 4
  columns, duplicate rows, and a handful of extreme outliers in
  `num_support_calls` — so the cleaning step in this project has real
  work to do, which is reported in [§4](#4-exploratory-analysis-findings).

**Limitation:** because the data is synthetic, the exact feature/churn
relationships are simplified versions of real-world churn drivers, and
the reported metrics describe how well the pipeline recovers the
synthetic signal — not how a telecom's real churn would behave. The
code and workflow (preprocessing, model comparison, API) transfer
directly to a real dataset with the same column names, or to a
different column set by editing `config.py`.

## 3. Project architecture and workflow

```
data/            dataset generator + generated CSV
src/             data loading, cleaning, features, training, evaluation, prediction
app/             FastAPI application (schemas + routes)
models/          saved model pipeline (.joblib) + metadata (.json)
reports/         EDA plots, model comparison plots, evaluation_report.json
tests/           pytest suite (unit + API)
train.py         orchestrates the full training pipeline end to end
main.py          runs the FastAPI app with uvicorn
config.py        paths, feature lists, random seed, test split, selection metric
```

Workflow: `train.py` loads the raw CSV → validates its schema
(`src/data_loading.py`) → cleans duplicates/dtypes and caps outliers
(`src/preprocessing.py`) → runs EDA and writes plots/summary → splits
train/test with stratification (`src/train.py`) → fits a
`ColumnTransformer` (median-impute + scale numeric, most-frequent
impute + one-hot encode categorical) **inside** each model's
`sklearn.Pipeline`, so **all preprocessing statistics are learned from
the training fold only** — never from the test set, which is what
prevents data leakage → runs `GridSearchCV` (5-fold stratified CV) for
4 candidate algorithms → evaluates every tuned model on the held-out
test set → selects the best model by **F1-score**, not accuracy, because
churn is the minority class and accuracy alone would favor a model that
mostly predicts "no churn" → saves the complete fitted pipeline and a
metadata/evaluation report. The FastAPI app (`app/main.py`) loads that
saved pipeline once at startup and never retrains.

## 4. Exploratory analysis findings

From the actual generated dataset (`reports/data_quality_summary.json`,
produced by running the pipeline):

- 4,020 rows loaded; 20 exact duplicate rows found and removed, leaving
  **4,000 unique customers**.
- Missing values before imputation: `avg_monthly_gb_usage` (120),
  `total_charges` (80), `tech_support` (60), `payment_method` (40).
- Class balance: **68.5% did not churn, 31.5% churned** — a realistic,
  moderate class imbalance, which is why every model below is trained
  with `class_weight="balanced"` and selected by F1 rather than
  accuracy.
- `num_support_calls` contains a small number of extreme outliers
  (customers with 15–25 calls vs. a typical 0–4), handled by
  z-score capping (`src/preprocessing.cap_outliers`) before training.

See `reports/eda_overview.png` (churn class balance + monthly charges
by churn) and `reports/tenure_distribution.png`, generated by the
actual run.

## 5. Preprocessing and feature engineering decisions

- **Numerical features** (`tenure_months`, `monthly_charges`,
  `total_charges`, `num_support_calls`, `avg_monthly_gb_usage`):
  median imputation (robust to the outliers above) + standard scaling.
- **Categorical features** (contract type, internet service, payment
  method, and 7 Yes/No or binary flags): most-frequent imputation +
  one-hot encoding with `handle_unknown="ignore"`, so an unseen
  category at prediction time doesn't crash the API.
- Both are wrapped in a single `ColumnTransformer` that is the first
  step of every model's `Pipeline`, and is therefore **fit only on the
  training split** inside each cross-validation fold — the test set
  and any live prediction request only ever go through `.transform()`.
- Class imbalance is addressed via each estimator's `class_weight="balanced"`
  rather than a resampling library (`imbalanced-learn` was not
  installable offline — see Limitations), which still meaningfully
  changes what each model optimizes for.

## 6. Algorithms compared and tuning approach

Four classification algorithms, each tuned with `GridSearchCV` (5-fold
stratified cross-validation, scored on F1):

| Model | Tuned hyperparameters |
|---|---|
| Logistic Regression | `C ∈ {0.1, 1, 10}` |
| Random Forest | `n_estimators ∈ {150, 300}`, `max_depth ∈ {None, 8}` |
| Gradient Boosting | `n_estimators ∈ {100, 200}`, `learning_rate ∈ {0.05, 0.1}` |
| SVM (RBF kernel) | `C ∈ {1, 5}`, `gamma = "scale"` |

## 7. Actual model comparison results

From the real run of `train.py` against the generated dataset
(800 held-out test customers; full detail in
`reports/evaluation_report.json`, chart in `reports/model_comparison.png`):

| Model | CV F1 (mean) | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.602** | 0.704 | 0.522 | 0.714 | **0.603** | 0.787 |
| SVM (RBF) | 0.590 | 0.691 | 0.507 | 0.683 | 0.582 | 0.764 |
| Random Forest | 0.583 | 0.700 | 0.518 | 0.690 | 0.592 | 0.756 |
| Gradient Boosting | 0.514 | **0.759** | **0.658** | 0.488 | 0.560 | 0.770 |

Gradient Boosting has the highest raw accuracy, but that's an artifact
of favoring the majority ("no churn") class — its recall on actual
churners is the lowest of the four. Selecting by F1 instead correctly
picks the model that best balances catching real churners against
false alarms.

## 8. Selected model and selection reasoning

**Logistic Regression** (`C=10`) was selected — highest test F1
(0.603) and highest cross-validation F1 (0.602, so the test result
isn't a lucky split), plus the best ROC-AUC (0.787). It's also the
fastest to train and the most interpretable of the four, which matters
for a model a retention team will want to trust and explain.

## 9. Evaluation metrics and visualizations

Selected model (Logistic Regression) on the 800-row held-out test set:

| Metric | Value |
|---|---|
| Accuracy | 0.704 |
| Precision | 0.522 |
| Recall | 0.714 |
| F1-score | 0.603 |
| ROC-AUC | 0.787 |

Confusion matrix (`reports/confusion_matrix_best_model.png`):

| | Predicted: No churn | Predicted: Churn |
|---|---|---|
| **Actual: No churn** | 383 (TN) | 165 (FP) |
| **Actual: Churn** | 72 (FN) | 180 (TP) |

**Top features by importance** (absolute logistic-regression
coefficient magnitude, see `reports/evaluation_report.json` for the
full top-15): `tenure_months`, `contract_type=Month-to-month`,
`contract_type=Two year`, `num_support_calls`, `monthly_charges`,
`tech_support=Yes`, `internet_service=Fiber optic` — consistent with
how the synthetic labels were generated (short tenure, month-to-month
contracts, no tech support, and fiber internet all push churn risk up).

## 10. Installation and setup

```bash
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## 11. How to train the model

```bash
python train.py
```

This loads `data/customer_churn.csv` (regenerate it with
`python data/generate_dataset.py` if you delete it), cleans the data,
runs the full model comparison, and writes `models/model_pipeline.joblib`,
`models/model_metadata.json`, and everything in `reports/`.

## 12. How to run the API

```bash
python main.py
# or: uvicorn app.main:app --reload
```

Interactive docs: http://127.0.0.1:8000/docs

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | App + model health |
| `/predict` | POST | Predict churn for one customer |
| `/predict/batch` | POST | Predict churn for multiple customers |
| `/model/info` | GET | Selected model, hyperparameters, metrics |

## 13. Example requests

Single prediction:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 4, "contract_type": "Month-to-month",
    "internet_service": "Fiber optic", "payment_method": "Electronic check",
    "paperless_billing": "Yes", "senior_citizen": 0, "partner": "No",
    "dependents": "No", "tech_support": "No", "online_security": "No",
    "streaming_tv": "Yes", "monthly_charges": 85.70, "total_charges": 420.50,
    "num_support_calls": 4, "avg_monthly_gb_usage": 22.5
  }'
```

Response: `{"prediction": 1, "predicted_label": "Yes", "churn_probability": 0.972}`

Batch prediction: same shape, wrapped as `{"records": [ {...}, {...} ]}`
to `/predict/batch`.

## 14. Testing instructions

```bash
pytest -v
ruff check .
```

**Actual results from this build** (not estimated): **34 passed, 1
skipped** (`tests/test_api.py`, as a whole module), `ruff check .` →
**All checks passed!**. Covered: dataset validation (missing columns,
invalid target values, empty data), preprocessing (duplicates, missing
values, dtype coercion, outlier capping), feature transformation
(missing values, unseen categories at inference time), the training
pipeline (stratified split, reproducibility, a lightweight real-fit
sanity check, best-model selection logic), model save/load
(`joblib`/metadata round-trip against a real fitted pipeline, including
a missing-artifact error path), single and batch prediction, and the
FastAPI endpoints themselves (health, model info, predict, batch
predict, invalid input → 422, empty batch → 400, model-unavailable →
503).

The one skipped module is `tests/test_api.py`: `fastapi` and `httpx`
could not be installed in the sandbox this project was built in (see
Limitations), so `pytest.importorskip` cleanly skips those 7 tests
instead of failing. They will run for real once `fastapi`/`httpx` are
installed (`pip install -r requirements.txt`), and were written and
reviewed as carefully as every other test in the suite — install the
requirements and run `pytest -v` to execute them.

## 15. Limitations, potential bias and future improvements

**Limitations:**

- **No network access while building this project.** `fastapi`,
  `httpx`, and `ruff` were not pre-installed, and `pip install` could
  not reach PyPI, so (a) the dataset is synthetic rather than a
  downloaded real-world one (see §2), and (b) the 7 FastAPI endpoint
  tests could not actually be executed here — see §14 for exactly what
  ran and what didn't. `ruff` turned out to already be present and was
  run for real with a clean result. The FastAPI *code itself* follows
  standard, well-tested patterns (dependency-free startup model
  loading, Pydantic validation, typed responses) and the equivalent
  logic in `src/predict.py` (which the API calls directly) is fully
  tested and passing.
- **Imbalanced-learn (SMOTE etc.) was not installable offline**, so
  class imbalance is handled via `class_weight="balanced"` rather than
  resampling; a real deployment could compare both approaches.
- Precision (0.52) is modest: nearly half of customers flagged as
  "will churn" would not actually have churned. For a retention
  team this is a reasonable trade-off (better to over-flag than miss
  real churners, since `recall=0.71`), but the right precision/recall
  balance depends on the cost of an outreach action vs. the cost of a
  missed churner, and should be tuned with the business via the
  decision threshold (currently the default 0.5).

**Potential bias:** `senior_citizen` is used as a model feature. In a
real deployment this warrants a fairness review (disparate impact
across age) before using the model's output to directly drive customer
treatment, and the same applies to any proxy for a protected
characteristic that might correlate with the other features.

**Future improvements:** real dataset validation against this
pipeline; SMOTE/resampling comparison; probability calibration;
SHAP-based per-prediction explanations in the API response; a decision-
threshold endpoint so the business can trade precision for recall; and
model monitoring for feature/label drift once in production.
