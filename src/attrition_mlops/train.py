import pathlib

import mlflow
import mlflow.sklearn
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from attrition_mlops.contract import CATEGORIES, NUMERIC

CATEGORICAL_COLS = list(CATEGORIES.keys()) + ["uses_ai_tools_at_work"]
FEATURE_COLS = NUMERIC + CATEGORICAL_COLS
TARGET_COL = "attrition"

TRAIN_MONTHS = [f"2026-{m:02d}" for m in range(1, 8)]  # 01 to 07
VAL_MONTHS = ["2026-08", "2026-09"]  # Out-of-time validation


def load_silver_months(
    months: list[str], silver_dir: str = "data/silver"
) -> pd.DataFrame:
    dfs = [pd.read_parquet(pathlib.Path(silver_dir) / f"{m}.parquet") for m in months]
    return pd.concat(dfs, ignore_index=True)


def build_pipeline(
    n_estimators: int = 200, learning_rate: float = 0.05, num_leaves: int = 31
) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ]
    )
    clf = LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline(steps=[("prep", preprocessor), ("model", clf)])


def train_and_log(
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "attrition-ops",
    model_name: str = "attrition-lgbm",
) -> dict:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    train_df = load_silver_months(TRAIN_MONTHS)
    val_df = load_silver_months(VAL_MONTHS)

    X_train, y_train = (
        train_df[FEATURE_COLS],
        (train_df[TARGET_COL] == "Yes").astype(int),
    )
    X_val, y_val = val_df[FEATURE_COLS], (val_df[TARGET_COL] == "Yes").astype(int)

    with mlflow.start_run(run_name=f"lgbm_est{n_estimators}_lr{learning_rate}") as run:
        params = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "train_months": f"{TRAIN_MONTHS[0]}..{TRAIN_MONTHS[-1]}",
            "val_months": f"{VAL_MONTHS[0]}..{VAL_MONTHS[-1]}",
        }
        mlflow.log_params(params)

        pipeline = build_pipeline(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
        )
        pipeline.fit(X_train, y_train)

        val_probs = pipeline.predict_proba(X_val)[:, 1]
        metrics = {
            "val_roc_auc": round(float(roc_auc_score(y_val, val_probs)), 5),
            "val_pr_auc": round(float(average_precision_score(y_val, val_probs)), 5),
            "val_log_loss": round(float(log_loss(y_val, val_probs)), 5),
        }
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name=model_name,
        )

        return {
            "run_id": run.info.run_id,
            "model_name": model_name,
            "metrics": metrics,
        }
