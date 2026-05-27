# Design Rationale

## Repository structure

The repo separates concerns into clear boundaries:

- `src/data/` — data loading and target construction only; no model logic
- `src/features/` — pipeline builder and feature selection; the boundary between raw data and the ML object
- `src/models/` — artifact serialization and versioning; no training logic
- `api/` — FastAPI application; depends on `src/models/artifacts` for loading, nothing else
- `scripts/` — CLI entrypoints that wire the above together
- `configs/` — all tuneable parameters; no magic numbers in code
- `tests/` — test suite covering software behavior and ML-system edge cases

This structure means you can change the model algorithm without touching the API,
change the API schema without touching training logic, and change the artifact store
without touching either.

## Artifact strategy

**Single Pipeline object.** The most important decision is saving one sklearn `Pipeline`
(preprocessor + model) rather than two separate artifacts. This guarantees training/inference
parity: the exact same `pipeline.predict_proba(X)` call is used at eval time and at serve time.
There is no code path where different transformations could be applied.

**Versioned immutable directories.** Each training run produces a new `models/v{N}/` directory
containing `pipeline.pkl` and `meta.json`. Directories are never overwritten. Rollback means
setting `MODEL_VERSION=v{N-1}` in the environment — no re-training, no artifact reconstruction.

**SHA-256 integrity check.** On load, the artifact hash is verified against the value stored in
`meta.json` at save time. This catches silent corruption and proves the artifact has not been
modified since training.

**`meta.json` as the feature contract.** The ordered `feature_cols` list in `meta.json` is used
to `reindex` the inference DataFrame at serve time. This prevents column order mismatches when
the input JSON does not include every feature.

## API design

**Strict schema validation.** `model_config = {"extra": "forbid"}` on the Pydantic request model
means any unknown field causes a 422 at the API boundary. Upstream schema changes break loudly
here — not silently mid-pipeline. This is the correct behavior for a production service.

**Fail-fast on startup.** The `lifespan` context manager loads artifacts before the server accepts
requests. If the artifact directory is missing or the integrity check fails, the server refuses
to start. This is preferable to serving requests with a broken or absent model.

**`/model-info` endpoint.** Returns version, algorithm, feature count, training metrics, and a
truncated artifact hash. This makes the running model observable without inspecting the filesystem.
It also makes rollback verification trivial: check the version string before and after.

## Trade-offs

**Logistic Regression over gradient boosting.** The assignment explicitly deprioritizes raw
accuracy in favor of operational maturity. Logistic Regression is faster to train, produces
calibrated probabilities, and has no hyperparameters that require tuning. A more complex model
would add debugging surface area without improving the submission on the actual evaluation criteria.

**Local MLflow over a managed experiment tracker.** Satisfies the tracking requirement without
requiring any external service. MLflow's local filesystem backend is sufficient for this scope;
migrating to a managed backend (Databricks, Azure ML) would require changing one URI string.

**`handle_unknown='ignore'` on OneHotEncoder.** Inference traffic may contain categorical values
not seen during training (new hospital types, new diagnosis codes, new medication names). Ignoring
them produces all-zero columns and preserves pipeline stability. The alternative — raising an
error — would require a separate out-of-vocabulary handling layer with no benefit for this use case.

## What I would improve with more time

1. Decision threshold calibration with a held-out calibration set
2. Fairness evaluation disaggregated by race, gender, and age
3. Input feature distribution logging for drift detection
4. Pydantic schema versioning alongside model versioning
5. GitHub Actions CI running tests and linting on every push
6. Integration test that builds the Docker image and runs inference end-to-end
