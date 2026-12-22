# JusticeClock Architecture

JusticeClock is a survival-analysis research prototype for historical Indian
court case durations. The codebase separates data processing, training,
inference, application services, and visualization into small modules that can
be tested independently.

## Module map

| Module | Responsibility |
|---|---|
| `justiceclock.config` | Central settings, canonical column names, model features, and all artifact paths. |
| `justiceclock.load` | Lazy CSV readers for real source files and the synthetic sample. |
| `justiceclock.clean` | Date validation, deduplication, right-censoring, and duration derivation. |
| `justiceclock.features` | Leakage-aware filing-time features and train-fitted one-hot encoding. |
| `justiceclock.dataset` | Builds cleaned, in-scope Parquet datasets from source or sample data. |
| `justiceclock.sample_data` | Generates the reproducible synthetic demo dataset. |
| `justiceclock.model` | Survival preprocessor, time split, model fitting, and prediction primitives. |
| `justiceclock.training` | Nested chronological validation, model selection, evaluation, and artifact writes. |
| `justiceclock.evaluate` | Censoring-aware metrics (Harrell/Uno C-index, IBS) and calibration summaries. |
| `justiceclock.explain` | Cox hazard-ratio tables and SHAP summaries in plain language. |
| `justiceclock.inference` | Model-bundle validation, case-profile prediction, and local SHAP explanations. |
| `justiceclock.export` | Compact Parquet and JSON files consumed by the Streamlit app. |
| `justiceclock.api` | High-level programmatic entry points for app data loading and case prediction. |
| `justiceclock.eda` | Kaplan-Meier figures and log-rank group comparisons. |
| `justiceclock.visualization` | Reusable Plotly figures used by the app. |
| `justiceclock.utils` | Shared helpers for synthetic detection, JSON I/O, filenames, and logging. |
| `edges` (`app/`) | Streamlit pages and shared UI helpers built on the API and visualization modules. |
| `scripts/` | Thin CLI wrappers around `dataset`, `sample_data`, `training`, and `export`. |

## Data flow

```mermaid
flowchart LR
    A[Raw CSVs or synthetic sample] --> B[load]
    B --> C[clean]
    C --> D[dataset]
    D --> E[features]
    E --> F[model + evaluate + explain]
    F --> G[training]
    G --> H[(models/ and reports/)]
    D --> I[export]
    H --> I
    I --> J[(data/app/)]
    J --> K[api]
    H --> L[inference]
    K --> M[Streamlit app]
    L --> M
    M --> N[visualization charts]
```

## Configuration and paths

All artifact locations live in `src/justiceclock/config.py`. Scripts and app
modules import these values instead of hardcoding paths. The three artifact
directories can be redirected with environment variables:

| Variable | Default |
|---|---|
| `JUSTICECLOCK_DATA_DIR` | `<project_root>/data` |
| `JUSTICECLOCK_REPORTS_DIR` | `<project_root>/reports` |
| `JUSTICECLOCK_MODELS_DIR` | `<project_root>/models` |

Derived paths such as `SYNTHETIC_DATASET_PATH`, `REAL_DATASET_PATH`,
`BEST_MODEL_PATH`, `APP_SUMMARY_PATH`, and `METRICS_PATH` are properties of
`PathSettings` and re-exported as module constants.

## Pipeline entry points

```bash
# 1. Generate or load a dataset
PYTHONPATH=src python scripts/make_sample_data.py
PYTHONPATH=src python scripts/build_dataset.py --sample

# 2. Train, evaluate, explain, and save models
PYTHONPATH=src python scripts/train.py --sample

# 3. Export compact app data
PYTHONPATH=src python scripts/export_app_data.py --sample

# 4. Run the Streamlit app
streamlit run app/Home.py
```

Each script now imports its implementation from the `justiceclock` package, so
the same operations are also available programmatically:

```python
from justiceclock.api import load_app_data, predict_profile
from justiceclock.dataset import build_dataset
from justiceclock.export import export_app_data
from justiceclock.training import train_and_evaluate
```

## Inference contract

`justiceclock.inference.load_model_bundle` loads and validates joblib bundles
with `model_type`, `model`, and `preprocessor` keys. A case profile is a
one-row Polars DataFrame with the model feature columns. The profile prediction
helper returns a `CasePrediction` dataclass with the time grid, survival curve,
median crossing time, resolution probabilities at 1, 2, and 3 years, and the
local SHAP summary.

## Interface screenshots

| Page | Screenshot |
|---|---|
| Home | ![Home page](screenshots/home.png) |
| Case Predictor | ![Case Predictor results](screenshots/case_predictor.png) |
| District Explorer | ![District Explorer](screenshots/district_explorer.png) |
| Insights | ![Insights](screenshots/insights.png) |
| About & Ethics | ![About and Ethics](screenshots/about_ethics.png) |

## Testing and quality tools

- `pytest` discovers tests in `tests/` with `pythonpath = ["src"]` from
  `pyproject.toml`.
- Ruff and Black are configured in `pyproject.toml`.
- Pre-commit hooks in `.pre-commit-config.yaml` run Ruff, Black, and basic file
  hygiene checks before each commit.

```bash
ruff check .
black --check .
pytest
pre-commit run --all-files
```
