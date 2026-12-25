# AttritionOps : End to End Employee Attrition MLOps Pipeline

An end to end, MLOps system for predicting employee attrition using **Dagster, Pandera, Evidently, MLflow, ONNX Runtime, Litestar, and Docker Compose**.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Dagster](https://img.shields.io/badge/Orchestration-Dagster-7C3AED?logo=dagster&logoColor=white)
![MLflow](https://img.shields.io/badge/Experiment_Tracking-MLflow-0194E2?logo=mlflow&logoColor=white)
![ONNX](https://img.shields.io/badge/Inference-ONNX-005CED?logo=onnx&logoColor=white)
![Docker](https://img.shields.io/badge/Containerized-Docker-2496ED?logo=docker&logoColor=white)
![Litestar](https://img.shields.io/badge/API-Litestar-333333?logo=litestar&logoColor=white)
![License](https://img.shields.io/badge/License-See_LICENSE.md-green)
![MLOps](https://img.shields.io/badge/Domain-MLOps-orange)

The dataset is inspired by the Employee Attrition & HR Analytics 2026 Dataset (~700k rows across 28 features, ~17.8% positive attrition rate), partitioned into 12 simulated monthly batches (2026-01 through 2026-12) with injected covariate drift (2026-10, 2026-11) and a schema contract violation (2026-12).

- **Dataset source:** Download `train.csv`, `test.csv`, and `sample_submission.csv` from Kaggle.
- **System design and data flow:** See [ARCHITECTURE.md](ARCHITECTURE.md).
- **Package internals:** See [src/attrition_mlops/README.md](src/attrition_mlops/README.md).
- **License:** See [LICENSE.md](LICENSE.md).

## Key MLOps Capabilities

1. **Simulated monthly batches and data contracts (Pandera):** Enforces column presence, data types, physical numeric bounds, and allowed categories automatically quarantining corrupted batches (2026-12 missing `burnout_score`).
2. **Partitioned orchestration (Dagster):** Materializes and backfills monthly Bronze (`data/raw`) and Silver (`data/silver`) Parquet partitions with automated asset checks.
3. **Statistical and visual drift monitoring (SciPy + Evidently):** Computes Population Stability Index (PSI) and Kolmogorov Smirnov (KS) tests against a 6 month baseline (2026-01–2026-06), triggering non blocking warnings and interactive HTML drift reports when `overtime_hours_per_week` shifts in months 10 – 11.
4. **Time ordered training and registry (LightGBM + MLflow):** Trains on months 01–07 and validates out of time on months 08–09 to prevent data leakage, logging ROC AUC (0.83457), PR AUC, and Log Loss to MLflow.
5. **ONNX export with parity and regression gates (onnxmltools + ONNX Runtime):** Compiles the full Scikit Learn preprocessing + LightGBM pipeline into `champion.onnx`, verifying prediction parity within `1e-5` (1.7e-7 actual) and blocking any candidate model that scores below the active champion.
6. **Low latency inference and dashboard (Litestar + SQLite):** Serves real time predictions with SHA-256 schema contract verification, UUID request tracing, SQLite latency logging, interactive OpenAPI docs (`/schema`), and a built in web simulator (`/`).

## Screenshots

The screenshots below are stored in [`docs/images/`](docs/images/). Keep the filenames and capitalization exactly as shown.

### Inference Dashboard and Live Simulator

The dashboard provides the browser based interface for submitting employee features and viewing live inference results.

![AttritionOps inference dashboard](docs/images/dashboard.png)

### Interactive API Documentation

The Litestar API exposes interactive OpenAPI documentation at `/schema`.

![Interactive API documentation](docs/images/Api_docs.png)

### API Prediction Test

A live prediction request and its response can be inspected from the API documentation interface.

![API prediction test](docs/images/Api_docs_predict_test.png)

### Dagster Data Batches and Partitions

The Dagster UI provides visibility into the monthly data batches and partitioned assets.

![Dagster data batches](docs/images/dagster_data_batch.png)

### Dagster Processing and Asset Checks

The processing view shows the orchestration flow and the validation / monitoring work performed by Dagster.

![Dagster processing](docs/images/dagster_processing.png)

### MLflow Experiment Tracking and Model Comparison

MLflow records training runs and supports comparison of candidate models with the registered champion.

![MLflow experiment and model comparison](docs/images/mlflow_comparison.png)

## Quickstart

### Option A: Run Everything with Docker Compose

1. Place the Kaggle CSV files inside `data/source/` and generate the 12 monthly batches:

   ```bash
   uv run python scripts/make_batches.py
   ```

2. Start both the Litestar inference app (`:8000`) and Dagster webserver (`:3000`):

   ```bash
   docker compose up --build
   ```

3. Open the services in your browser:

   - Inference dashboard: <http://127.0.0.1:8000>
   - Interactive API docs: <http://127.0.0.1:8000/schema>
   - Dagster orchestrator: <http://127.0.0.1:3000>

### Option B: Local Development with uv

Install dependencies:

```bash
uv sync
```

Generate the 12 monthly Parquet partitions:

```bash
uv run python scripts/make_batches.py
```

Launch the Dagster UI to materialize Silver batches and drift reports:

```bash
uv run dagster dev
```

Train and register candidate models in MLflow:

```bash
uv run python -c "from attrition_mlops.train import train_and_log; train_and_log(n_estimators=250, learning_rate=0.05)"
```

Export to ONNX and run parity and regression gates:

```bash
uv run python -c "from attrition_mlops.export_onnx import export_and_gate; export_and_gate()"
```

Start the Litestar API and UI:

```bash
uv run uvicorn attrition_mlops.api.app:app --reload --port 8000
```

Run the automated test suite (with an isolated temporary SQLite DB):

```bash
uv run pytest
```
