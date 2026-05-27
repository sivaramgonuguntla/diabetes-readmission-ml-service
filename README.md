# Diabetes Readmission Prediction Service

Binary classification service predicting whether a patient encounter will result in
hospital readmission within 30 days. Built on the UCI Diabetes 130-US Hospitals
1999–2008 dataset.

---

## Setup

```bash
git clone <repo>
cd diabetes_readmission
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## Data access

The training script downloads the dataset automatically from the UCI ML Repository:

```
https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip
```

Or download manually and place at `data/raw/diabetic_data.csv`.

**Missing values:** The dataset uses `?` as a sentinel for missing values in several
columns (`race`, `weight`, `payer_code`, `medical_specialty`). These are converted to
`NaN` on load via `pd.read_csv(na_values=['?'])`.

**Sensitive fields:** `race`, `gender`, and `age` are present in the feature set and
documented in the model card. See `MODEL_CARD.md` for limitations.

---

## Train

```bash
python scripts/train.py
# or with explicit config
python scripts/train.py --config configs/default.yaml
```

Produces a versioned artifact directory under `models/v{N}/` containing:
- `pipeline.pkl` — sklearn Pipeline (preprocessor + model, single serialized object)
- `meta.json` — version, algorithm, feature list, metrics, artifact SHA-256

MLflow tracking UI:
```bash
mlflow ui --backend-store-uri mlruns
# open http://localhost:5000
```

### With Docker:
```bash
docker compose --profile train up train
```

---

## Evaluate

Metrics are logged during training and stored in `meta.json` and MLflow:
- ROC-AUC (primary)
- F1, Precision, Recall on 20% held-out test split

---

## Serve

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### With Docker:
```bash
docker build -t diabetes-readmission .
docker run -p 8000:8000 -v $(pwd)/models:/app/models diabetes-readmission
```

API docs available at `http://localhost:8000/docs`

**Environment variables:**
| Variable | Default | Description |
|---|---|---|
| `CONFIG_PATH` | `configs/default.yaml` | Path to config file |
| `ARTIFACTS_DIR` | `models` | Directory containing versioned artifacts |
| `MODEL_VERSION` | (latest) | Specific version to load, e.g. `v2` |

---

## Test

```bash
pytest tests/ -v
```

Key tests:
- `test_pipeline_parity` — proves the API path and direct pipeline call produce identical output
- `test_unseen_categorical_does_not_crash` — proves `handle_unknown='ignore'` works at serve time
- `test_extra_field_returns_422` — proves schema validation rejects unknown upstream columns

---

## API reference

### `POST /predict`

Request body (all fields optional except for inference quality):
```json
{
  "race": "Caucasian",
  "gender": "Male",
  "age": "[70-80)",
  "time_in_hospital": 5,
  "num_lab_procedures": 40,
  "num_medications": 10,
  "insulin": "No",
  "diabetesMed": "Yes"
}
```

Response:
```json
{
  "readmitted_within_30d": false,
  "readmission_probability": 0.1234,
  "model_version": "v1"
}
```

### `GET /health`
```json
{"status": "ok", "model_loaded": true}
```

### `GET /model-info`
```json
{
  "model_version": "v1",
  "trained_at": "2026-05-26T14:32:00+00:00",
  "algorithm": "LogisticRegression",
  "n_features": 34,
  "metrics": {"roc_auc": 0.712, "f1": 0.38},
  "artifact_sha": "a3f9bc8d1e2f4a6b..."
}
```

---

## Limitations

- Trained on US hospital encounters from 1999–2008; likely temporal drift on modern populations
- Class imbalance (~11% positive rate); F1 is low — set decision threshold based on clinical cost tradeoff
- Sensitive attributes (`race`, `gender`, `age`) are present; no fairness constraints applied
- Not validated for clinical deployment — intended as a production engineering demonstration

---

## What I would improve with more time

1. **Threshold tuning** — expose threshold as a config param; choose based on recall/precision tradeoff for clinical context
2. **Fairness analysis** — evaluate performance disaggregated by race/age brackets using Fairlearn
3. **Drift monitoring** — log input feature distributions per request for comparison against training stats
4. **Schema versioning** — version the Pydantic request schema alongside the model artifact
5. **Integration tests** — end-to-end Docker test that trains and serves in a clean container
6. **CI pipeline** — GitHub Actions running tests + linting on every push
