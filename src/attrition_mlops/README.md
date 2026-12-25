# `attrition_mlops` Core Package

This package contains the core data validation, drift detection, model training, ONNX gating, orchestration, and serving modules for AttritionOps.

![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-00A000)
![Pandera](https://img.shields.io/badge/Data_Validation-Pandera-663399)
![Evidently](https://img.shields.io/badge/Drift_Monitoring-Evidently-FF6B35)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)
![uv](https://img.shields.io/badge/Package_Manager-uv-DE5FE9)

## Module Map

```text
src/attrition_mlops/
├── __init__.py
├── contract.py       # Pandera DataFrameSchema, physical ranges, and allowed categories
├── drift.py          # PSI & KS statistical drift checks + Evidently HTML report generator
├── train.py          # Time-ordered Scikit-Learn + LightGBM pipeline & MLflow logging
├── export_onnx.py    # skl2onnx/onnxmltools conversion, 1e-5 parity check, & AUC gate
├── defs.py           # Dagster partitioned assets (Bronze/Silver/Drift) & asset checks
└── api/
    ├── __init__.py
    ├── app.py        # Litestar REST + HTML server, ONNX Runtime session, SQLite logger
    └── templates/
        └── index.html # Zero-dependency dark UI simulator & live inference log viewer
```

## Module Responsibilities

- **`contract.py`:** Defines `NUMERIC` (20 features), `CATEGORIES` (6 string columns), `UPPER_LIMITS`, and `validate(batch)`. Uses `coerce=True` so drifted floating-point values pass while missing columns or out of bounds values raise `pa.errors.SchemaErrors`.
  
- **`drift.py`:** Compares incoming partitions against the 2026-01–2026-06 reference window using decile based Population Stability Index (`compute_psi`), two sample Kolmogorov Smirnov tests (`ks_2samp`), and `DataDriftPreset` HTML reports saved to `reports/drift/`.
  
- **`train.py`:** Encapsulates `ColumnTransformer` (`OneHotEncoder` + numeric passthrough) and `LGBMClassifier` inside a single `sklearn.pipeline.Pipeline` so preprocessing is compiled directly into the exported ONNX graph eliminating training serving skew.
  
- **`export_onnx.py`:** Loads a registered MLflow model version, converts it to ONNX opset 15 (`zipmap=False`), verifies max probability delta < `1e-5` against Scikit Learn, checks validation ROC AUC against `models/champion_meta.json`, and atomically promotes passing models to `models/champion.onnx`.
  
- **`defs.py`:** Exposes `raw_batch`, `validated_batch`, `drift_report`, and `trained_model` alongside `check_raw_batch_contract` (blocking error on failure) and `check_batch_drift` (non-blocking WARN severity when `max_psi > 0.05`).
 
- **`api/app.py`:** Loads `champion.onnx` into `onnxruntime.InferenceSession` at startup, validates payloads with Pydantic (`EmployeeFeatures`), logs every prediction with UUID and millisecond latency to SQLite (`PREDICTIONS_DB_PATH`), and verifies runtime schema alignment via `get_contract_hash()`.

## Related Documentation

- [Project overview](../../README.md)
- [System architecture](../../ARCHITECTURE.md)
- [License](../../LICENSE.md)
