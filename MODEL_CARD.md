# Model Card — Diabetes 30-Day Readmission Predictor

## Model details

| | |
|---|---|
| **Algorithm** | Logistic Regression (sklearn) |
| **Task** | Binary classification |
| **Positive label** | Readmission within 30 days |
| **Serialization** | sklearn Pipeline (preprocessor + model, single joblib artifact) |
| **Versioning** | Immutable versioned directories under `models/v{N}/` with SHA-256 integrity check |

## Intended use

Demonstrates a production-grade ML service pattern for a healthcare-adjacent tabular
prediction problem. Intended as a software engineering demonstration, **not for clinical use**.

## Training data

**Dataset:** UCI Diabetes 130-US Hospitals for Years 1999–2008  
**Source:** https://archive.ics.uci.edu/ml/datasets/diabetes%2b130-us%2bhospitals%2bfor%2byears%2b1999-2008  
**Records:** ~101,766 patient encounters  
**Target transformation:** `readmitted == '<30'` → positive (1); `'>30'` and `'NO'` → negative (0)

### Class distribution
Approximately 11% positive (readmitted within 30 days), 89% negative.

### Sensitive attributes present
`race`, `gender`, `age` are included as features. Their predictive contribution has not
been evaluated for fairness across demographic subgroups.

## Performance

Evaluated on a stratified 20% held-out test split. Metrics logged per training run in MLflow
and stored in `meta.json`.

| Metric | Approximate range |
|---|---|
| ROC-AUC | 0.65 – 0.72 |
| F1 (default threshold 0.5) | 0.25 – 0.40 |
| Precision | 0.30 – 0.45 |
| Recall | 0.25 – 0.40 |

F1 is low due to class imbalance. For deployment, the decision threshold should be
calibrated against clinical cost tradeoffs (false negatives in this domain are
typically more costly than false positives).

## Limitations and risks

1. **Temporal drift** — training data is from 1999–2008; clinical practice has changed substantially
2. **Population coverage** — US-only hospital encounters; not validated for other geographies
3. **Class imbalance** — naive threshold (0.5) yields poor recall; tune threshold before use
4. **Fairness** — performance disaggregated by race, gender, and age has not been evaluated;
   do not use for decisions affecting protected groups without a fairness audit
5. **Missing features** — high missingness in `weight`, `payer_code`, `medical_specialty`;
   imputed at median/constant, which may introduce bias
6. **Not validated clinically** — this model has not undergone clinical validation and
   must not be used for actual patient care decisions

## Ethical considerations

Healthcare prediction models can cause harm if misapplied. This model is provided
strictly as a software engineering demonstration. Any real-world clinical application
would require: IRB review, clinical validation, fairness auditing, and regulatory compliance.
