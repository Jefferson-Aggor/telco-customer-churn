# Telco Customer Churn — Prediction Service

An end-to-end machine learning system that identifies customers likely to cancel their subscription, served as a REST API on Google Cloud Run.

**Live demo:** [https://telco-customer-churn-866877537245.europe-west1.run.app/docs](https://telco-customer-churn-866877537245.europe-west1.run.app/docs)

```bash
curl -X POST https://telco-customer-churn-866877537245.europe-west1.run.app/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 28, "PhoneService": "Yes", "MultipleLines": "Yes",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 104.8, "TotalCharges": 3046.05
  }'
```

```json
{ "churn_probability": 0.6272, "churn_prediction": 1, "threshold": 0.25 }
```

---

## The problem

A telecom provider loses roughly 27% of its customer base. Retention is cheaper than acquisition, so the business wants to know **who is about to leave** in time to intervene — in this case with an automated email campaign.

That framing drives every modelling decision below. The intervention is cheap, so missing a churner costs more than emailing someone who was staying anyway. Recall matters more than precision, within limits.

## Results

| Metric           | Value   |
| ---------------- | ------- |
| PR-AUC           | `0.663` |
| Recall @ 0.25    | `0.818` |
| Precision @ 0.25 | `0.514` |
| Accuracy         | `0.746` |

Accuracy is listed last deliberately — see below.

### Choosing the operating point

The model outputs a probability; the threshold turns it into a decision. Lower the threshold and you catch more churners at the cost of contacting more people who were never going to leave.

| Threshold | Recall  | Precision | F1_1    |
| --------- | ------- | --------- | ------- |
| 0.50      | `0.687` | `0.546`   | `0.608` |
| 0.45      | `0.722` | `0.528`   | `0.610` |
| 0.40      | `0.765` | `0.519`   | `0.618` |
| 0.35      | `0.794` | `0.500`   | `0.614` |
| 0.30      | `0.821` | `0.482`   | `0.607` |
| **0.25**  | `0.842` | `0.465`   | `0.599` |

0.25 is the deployed default. It is a business decision, not a modelling one — the right value depends on how many emails the marketing team is willing to send and what unsubscribe rate they will tolerate.

## Architecture

```
data/raw/*.csv
      │
      ▼
  load_data ──► validate_raw_data ──► preprocess_data ──► tune ──► train
                (Great Expectations)   (clean + encode)  (Optuna)    │
                                                                     ▼
                                                        MLflow run + artifacts/model.pkl
                                                                     │
                                                                     ▼
                                                        Docker image ──► Cloud Run
                                                                              │
                                                                              ▼
                                                                    FastAPI /predict
```

Two separate systems. The training pipeline is an offline batch job that produces a model artifact. The serving container never sees training data and never calls `.fit()` — its only link to the pipeline is the artifact it loads at startup.

## Key decisions

### Why recall, not accuracy

Predicting "nobody churns" for every customer scores **73.5% accuracy** on this dataset. Any model that fails to beat that comfortably is doing nothing, and accuracy alone cannot tell you which is which — the majority class dominates the metric.

Because the intervention is a cheap automated email, a missed churner costs far more than a wasted send. Recall is the metric the business cares about.

But recall alone is degenerate as an optimisation target: flag every customer and you score 100%. So the two decisions are separated. Models are compared on **PR-AUC**, which is threshold-free and sensitive to minority-class performance — a model with a better precision-recall curve gives more recall at every precision floor. The **threshold** is then tuned afterwards to hit the recall target the campaign needs, subject to a precision floor below which the outreach list stops being worth acting on.

Model selection first, operating point second.

### Data validation as a gate

`validate_raw_data` runs a Great Expectations suite before any preprocessing: allowed values for all 17 categorical columns, ranges for the numerics, uniqueness of `customerID`, and a row-count bound. It raises rather than returning a flag, so bad data stops the pipeline instead of quietly reaching the model.

### Training/serving consistency

Encoding logic that lives in one place at training time and another at serving time is the most common way an ML service produces silently wrong predictions. Two safeguards here:

- `build_features` declares its categories explicitly, so `get_dummies(drop_first=True)` produces the same reference level on a single request as it did on the full training frame.
- `tests/test_skew.py` runs both paths over 100 rows and asserts all 25 encoded columns match. It fails the build if they ever diverge.

### Known limitation

The current artifact bundles a fitted `XGBClassifier` with a saved column list. A stronger design puts the fitted `ColumnTransformer` inside an sklearn `Pipeline`, so preprocessing travels with the model and no encoding code exists outside the pickle. That refactor is planned.

## Model

Gradient-boosted trees (XGBoost), tuned with Optuna over 5-fold stratified cross-validation, optimising PR-AUC. Logistic regression and random forest were evaluated as baselines.

Hyperparameters are saved to `params/xgb_best.yaml` so training is reproducible without re-running the search. All experiments are tracked in MLflow with parameters, metrics, and versioned model artifacts.

## Stack

| Layer               | Tool                          |
| ------------------- | ----------------------------- |
| Modelling           | XGBoost, scikit-learn         |
| Tuning              | Optuna                        |
| Data validation     | Great Expectations            |
| Experiment tracking | MLflow                        |
| Serving             | FastAPI, Pydantic, Uvicorn    |
| Container           | Docker                        |
| Deployment          | Google Cloud Run, Cloud Build |
| CI                  | GitHub Actions, pytest, ruff  |

## Running locally

```bash
conda create -n telco python=3.11
conda activate telco
pip install -r requirements-dev.txt

# train (add --tune to re-run the Optuna search)
python -m scripts.run_pipeline

# serve
uvicorn app.main:app --reload
```

Then open [telco-churn](https://telco-customer-churn-866877537245.europe-west1.run.app/docs).

### Docker

```bash
docker build -t telco-churn:local .
docker run -p 8080:8080 telco-churn:local
```

## Project layout

```
app/            FastAPI service — schemas, feature encoding, endpoints
src/
  data/         loading and preprocessing
  model/        tuning, training, pipeline definition
  utils/        Great Expectations validation suite
scripts/        pipeline entry point
artifacts/      trained model bundle
```

## Data

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 customers, 21 columns, 26.5% churn rate.

Two quirks worth knowing: `TotalCharges` contains blank strings for 11 customers with `tenure = 0` who have never been billed (filled with 0, not the median), and six service columns encode "No internet service" as a third level that is fully determined by `InternetService = No`.

## What I would do next

- Move preprocessing into the model artifact as a fitted `ColumnTransformer`
- Structured per-request logging as a prerequisite for drift monitoring
- Load testing to establish cold-start latency and throughput limits
- Uplift modelling — the business question is not "who will churn" but "who will churn _and_ can be persuaded to stay", which needs treatment/control data from a real campaign

## Licence

MIT
