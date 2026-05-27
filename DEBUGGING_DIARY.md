# Assumption Log

| # | Assumption | Rationale |
|---|---|---|
| 1 | `readmitted == '<30'` is the positive label | Assignment states "readmission within 30 days is positive" |
| 2 | `encounter_id` and `patient_nbr` are identifiers, not predictive features | They are unique-per-row keys; including them would cause data leakage |
| 3 | `examide` and `citoglipton` are dropped | Single-value columns with no variance — confirmed by `value_counts()` |
| 4 | Sensitive attributes (`race`, `gender`, `age`) are included as features | The assignment asks to *document* handling, not necessarily exclude. They are noted in the model card with fairness caveats |
| 5 | `weight` and `payer_code` columns are kept despite high missingness | The imputer handles them; excluding them requires a judgment call not specified in the assignment |
| 6 | Stratified split preserves the ~11% positive rate in train and test | Avoids train/test distribution mismatch on an imbalanced target |
| 7 | Default decision threshold is 0.5 | Reasonable default; threshold tuning requires clinical input on cost tradeoffs, which is out of scope |
| 8 | MLflow local filesystem backend is sufficient | The assignment prohibits paid services; a managed backend would be one config change |

---

# Debugging Diary

## Issue 1: `?` characters not treated as NaN

**When:** First data load attempt.

**Symptom:** `OneHotEncoder` raised a `ValueError` about unexpected values in the `race`
column — it was treating `"?"` as a valid category. When I called `df['race'].value_counts()`,
`"?"` appeared with ~2,273 occurrences.

**Root cause:** The UCI dataset uses `"?"` as a missing-value sentinel for several columns
(`race`, `weight`, `payer_code`, `medical_specialty`). Pandas does not recognize `"?"` as
`NaN` by default.

**Fix:** Added `na_values=["?"]` to `pd.read_csv(...)`. Documented this in the config under
`data.na_values` so it's explicit and reproducible. Verified fix with `df.isna().sum()` showing
the expected nulls in those columns.

**Production lesson:** Always inspect raw data with `value_counts(dropna=False)` before building
any pipeline. Sentinel values are common in healthcare datasets and not always documented.

---

## Issue 2: Column order mismatch between training and inference

**When:** Writing the `/predict` endpoint.

**Symptom:** When constructing a single-row `pd.DataFrame` from the JSON request body, the
column order depended on the order of keys in the JSON payload — which is not guaranteed to
match the order the `ColumnTransformer` was fit on. This caused silent wrong predictions (not
an error, because `ColumnTransformer` uses column names if the transformer knows them — but
this is a fragile assumption).

**Root cause:** `pd.DataFrame([request.model_dump()])` builds columns in Python dict insertion
order. If a client sends `{"insulin": "No", "race": "Caucasian", ...}` the columns come out
differently than during training.

**Fix:** Saved the ordered `feature_cols` list to `meta.json` at training time. At inference
time, the API calls `.reindex(columns=feature_cols)` on the input DataFrame before passing it
to the pipeline. Missing columns become `NaN` (handled by the imputer); extra columns are dropped.
This is the same defensive pattern used in production ML systems to handle schema evolution.

**Production lesson:** Never rely on dict/JSON key order for feature ordering. Explicitly
save and restore the feature contract as part of your artifact metadata.
