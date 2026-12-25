# System Architecture — AttritionOps

## End to End Pipeline and Serving Flow

```mermaid
flowchart TD
    subgraph Ingestion ["1. Ingestion & Data Contract (Dagster + Pandera)"]
        CSV["Kaggle Train CSV<br/>(699,689 rows)"] -->|scripts/make_batches.py| RAW["Bronze Partitions<br/>data/raw/2026-01..12.parquet"]
        RAW --> DAG_RAW["Dagster Asset: raw_batch"]
        DAG_RAW --> CHECK_SCHEMA{"Asset Check:<br/>Pandera Schema Contract"}
        CHECK_SCHEMA -->|"2026-12 Missing Column"| QUARANTINE["Blocked / Quarantined"]
        CHECK_SCHEMA -->|"2026-01..11 Valid"| SILVER["Silver Partitions<br/>data/silver/2026-01..11.parquet"]
    end

    subgraph Monitoring ["2. Drift Monitoring (SciPy + Evidently)"]
        SILVER -->|"01..06 Reference"| DRIFT["Dagster Asset: drift_report"]
        SILVER -->|"07..11 Current"| DRIFT
        DRIFT --> REPORT["Evidently HTML Reports<br/>reports/drift/2026-XX.html"]
        DRIFT --> CHECK_DRIFT{"Asset Check:<br/>Max PSI > 0.05?"}
        CHECK_DRIFT -->|"2026-10..11 Overtime Shift"| WARN["Dagster WARN Alert"]
        CHECK_DRIFT -->|"2026-07..09 Stable"| OK["Healthy"]
    end

    subgraph Training ["3. Training & Safe Release Gates (MLflow + ONNX)"]
        SILVER -->|"01..07 Train / 08..09 Val"| TRAIN["LightGBM + OneHotEncoder<br/>Scikit-Learn Pipeline"]
        TRAIN --> MLFLOW[("MLflow Registry<br/>sqlite:///mlflow.db")]
        MLFLOW --> EXPORT["skl2onnx / onnxmltools<br/>ONNX Conversion"]
        EXPORT --> GATE_PARITY{"Parity Gate:<br/>|SK - ORT| < 1e-5"}
        GATE_PARITY -->|Pass| GATE_AUC{"Regression Gate:<br/>AUC >= Champion AUC"}
        GATE_AUC -->|Block Worse Model| REJECT["Promotion Blocked"]
        GATE_AUC -->|Promote| CHAMP["models/champion.onnx<br/>+ champion_meta.json"]
    end

    subgraph Serving ["4. Real-Time Inference & UI (Litestar + Docker)"]
        CHAMP --> API["Litestar Server (:8000)<br/>ONNX Runtime CPU Session"]
        USER["HR Analyst / API Client"] -->|"GET / (Dashboard)"| API
        USER -->|"POST /predict (JSON)"| API
        API --> SQLITE[("SQLite Audit Logs<br/>data/predictions.db")]
    end
```

## Key Architectural Decisions

### 1. Zero Training Serving Skew via Unified ONNX Graphs

Instead of maintaining separate feature encoding logic in Python for training and serving, `OneHotEncoder` and `ColumnTransformer` are embedded inside the `sklearn.pipeline.Pipeline` before conversion via `skl2onnx`. `champion.onnx` accepts raw numeric tensors and raw categorical string tensors directly, guaranteeing identical transformations in batch evaluation and real-time API inference.

### 2. Two Stage Release Gate Before Production Promotion

Before `models/champion.onnx` is overwritten, candidate models from the MLflow Registry must pass two automated gates in `export_onnx.py`:

- **Numerical parity gate (`atol=1e-5`):** Runs out of time validation samples through both Scikit Learn and `onnxruntime.InferenceSession` to confirm conversion fidelity.
- **Metric regression gate:** Compares candidate validation ROC AUC against the active `champion_meta.json` (and a minimum 0.830 floor), preventing degraded models from reaching the serving container.

### 3. Contract Hash Verification

At export time, a truncated SHA-256 digest of `src/attrition_mlops/contract.py` (`contract_hash`) is written to `champion_meta.json`. The Litestar `/health` endpoint recomputes this hash live and flags `contract_in_sync: false` if schema rules change without retraining and re promoting the model.

### 4. Container Topology and Shared Volumes

`docker-compose.yml` builds a single Python 3.12 + uv image and runs two isolated services:

- **`litestar-api` (port 8000):** Serves the HTML inference simulator, OpenAPI/Scalar docs, and `/predict` endpoint.
- **`dagster` (port 3000):** Runs `dagster-webserver` and `dagster-daemon` for partitioned asset execution and backfills.
- **Shared host mounts (`./data`, `./models`, `./reports`, `./mlflow.db`):** Allow Dagster model promotions to become immediately available to the Litestar container while persisting SQLite prediction logs across container restarts.

## Related Documentation

- [Project overview](README.md)
- [Core package documentation](src/attrition_mlops/README.md)
- [License](LICENSE.md)
