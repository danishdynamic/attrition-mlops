import hashlib
import json
import pathlib

import mlflow
import mlflow.sklearn
import numpy as np
import onnxruntime as ort
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow.tracking import MlflowClient
from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
from sklearn.metrics import roc_auc_score

from attrition_mlops.contract import NUMERIC
from attrition_mlops.train import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    TARGET_COL,
    VAL_MONTHS,
    load_silver_months,
)

# Register LightGBM converter with skl2onnx
update_registered_converter(
    LGBMClassifier,
    "LightGbmLGBMClassifier",
    calculate_linear_classifier_output_shapes,
    convert_lightgbm,
    options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
)


def get_contract_hash() -> str:
    """Computes a SHA256 hash of contract.py so the API can verify schema alignment."""
    contract_bytes = pathlib.Path("src/attrition_mlops/contract.py").read_bytes()
    return hashlib.sha256(contract_bytes).hexdigest()[:12]


def _build_initial_types() -> list:
    types = [(col, FloatTensorType([None, 1])) for col in NUMERIC]
    for col in CATEGORICAL_COLS:
        types.append((col, StringTensorType([None, 1])))
    return types


def _prepare_onnx_inputs(df: pd.DataFrame) -> dict[str, np.ndarray]:
    inputs = {}
    for col in NUMERIC:
        inputs[col] = df[col].to_numpy(dtype=np.float32).reshape(-1, 1)
    for col in CATEGORICAL_COLS:
        inputs[col] = df[col].astype(str).to_numpy().reshape(-1, 1)
    return inputs


def export_and_gate(
    model_name: str = "attrition-lgbm",
    version: int | None = None,
    tracking_uri: str = "sqlite:///mlflow.db",
    champion_dir: str = "models",
    min_auc: float = 0.830,
    parity_atol: float = 1e-5,
) -> dict:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    # Pick latest version if none specified
    if version is None:
        versions = client.search_model_versions(f"name='{model_name}'")
        version = max(int(v.version) for v in versions)

    mv = client.get_model_version(name=model_name, version=str(version))
    sk_pipeline = mlflow.sklearn.load_model(f"models:/{model_name}/{version}")

    # Load out-of-time validation set (months 08-09)
    val_df = load_silver_months(VAL_MONTHS)
    X_val = val_df[FEATURE_COLS]
    y_val = (val_df[TARGET_COL] == "Yes").astype(int)

    sk_probs = sk_pipeline.predict_proba(X_val)[:, 1]
    candidate_auc = round(float(roc_auc_score(y_val, sk_probs)), 5)

    # Convert to ONNX (disable zipmap so output[1] is a clean [N, 2] float array)
    onnx_model = convert_sklearn(
        sk_pipeline,
        initial_types=_build_initial_types(),
        target_opset={"": 15, "ai.onnx.ml": 3},
        options={id(sk_pipeline.named_steps["model"]): {"zipmap": False}},
    )

    out_dir = pathlib.Path(champion_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = out_dir / f"candidate_v{version}.onnx"
    candidate_path.write_bytes(onnx_model.SerializeToString())

    # 1. Parity Gate: check ONNX Runtime vs Scikit-Learn probabilities
    sess = ort.InferenceSession(str(candidate_path), providers=["CPUExecutionProvider"])
    ort_outputs = sess.run(None, _prepare_onnx_inputs(X_val))
    ort_probs = ort_outputs[1][:, 1]

    max_diff = float(np.max(np.abs(sk_probs - ort_probs)))
    if not np.allclose(sk_probs, ort_probs, atol=parity_atol):
        raise ValueError(f"Parity gate failed! Max diff {max_diff:.2e} > {parity_atol}")

    # 2. Regression Gate: compare against existing champion (if any) and min_auc
    meta_path = out_dir / "champion_meta.json"
    champion_auc = min_auc
    if meta_path.exists():
        existing_meta = json.loads(meta_path.read_text())
        champion_auc = max(min_auc, float(existing_meta.get("val_roc_auc", min_auc)))

    if candidate_auc < champion_auc:
        raise ValueError(
            f"Regression gate blocked v{version}: AUC {candidate_auc} < champion {champion_auc}"
        )

    # Promote to champion
    champion_path = out_dir / "champion.onnx"
    champion_path.write_bytes(candidate_path.read_bytes())

    meta = {
        "model_name": model_name,
        "version": version,
        "run_id": mv.run_id,
        "val_roc_auc": candidate_auc,
        "parity_max_diff": round(max_diff, 8),
        "contract_hash": get_contract_hash(),
        "onnx_path": champion_path.as_posix(),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta
