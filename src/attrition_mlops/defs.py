import pathlib

import pandas as pd
import pandera.pandas as pa
from dagster import (
    AssetCheckExecutionContext,
    AssetCheckResult,
    AssetCheckSeverity,
    AssetExecutionContext,
    Definitions,
    StaticPartitionsDefinition,
    asset,
    asset_check,
)

from attrition_mlops.contract import validate
from attrition_mlops.drift import evaluate_numeric_drift, save_evidently_report
from attrition_mlops.train import train_and_log

monthly_partitions = StaticPartitionsDefinition([f"2026-{m:02d}" for m in range(1, 13)])

BASELINE_MONTHS = [f"2026-{m:02d}" for m in range(1, 7)]


@asset(partitions_def=monthly_partitions)
def raw_batch(context: AssetExecutionContext) -> pd.DataFrame:
    """Loads a single monthly parquet batch based on the partition key."""
    month_key = context.partition_key
    path = pathlib.Path(f"data/raw/{month_key}.parquet")
    df = pd.read_parquet(path)
    context.log.info(f"Loaded {len(df)} rows from {path}")
    return df


@asset_check(asset=raw_batch, partitions_def=monthly_partitions)
def check_raw_batch_contract(
    context: AssetCheckExecutionContext, raw_batch: pd.DataFrame
) -> AssetCheckResult:
    """Runs the Pandera data contract on the single partition's batch."""
    try:
        validate(raw_batch)
        return AssetCheckResult(
            passed=True,
            metadata={"rows": len(raw_batch), "status": "Valid schema"},
        )
    except pa.errors.SchemaErrors as e:
        return AssetCheckResult(
            passed=False,
            metadata={"error": str(e.failure_cases.to_dict())},
        )


@asset(partitions_def=monthly_partitions)
def validated_batch(
    context: AssetExecutionContext, raw_batch: pd.DataFrame
) -> pd.DataFrame:
    """Enforces schema contract and writes clean Silver parquet data."""
    clean_df = validate(raw_batch)
    silver_path = pathlib.Path(f"data/silver/{context.partition_key}.parquet")
    silver_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(silver_path, index=False)
    context.log.info(f"Saved validated batch to {silver_path}")
    return clean_df


@asset(partitions_def=monthly_partitions)
def drift_report(context: AssetExecutionContext, validated_batch: pd.DataFrame) -> dict:
    """Computes PSI/KS drift against months 01-06 and saves an Evidently HTML report."""
    month_key = context.partition_key
    if month_key in BASELINE_MONTHS:
        context.log.info(f"{month_key} is part of the reference baseline (01-06).")
        return {"max_psi": 0.0, "drifted_features": [], "feature_metrics": {}}

    ref_dfs = [pd.read_parquet(f"data/raw/{m}.parquet") for m in BASELINE_MONTHS]
    reference_df = pd.concat(ref_dfs, ignore_index=True)

    summary = evaluate_numeric_drift(reference_df, validated_batch)
    report_path = pathlib.Path(f"reports/drift/{month_key}.html")
    save_evidently_report(reference_df, validated_batch, report_path)

    context.log.info(
        f"Drift check for {month_key}: max_psi={summary['max_psi']}, "
        f"drifted={summary['drifted_features']}"
    )
    return summary


@asset_check(asset=drift_report, partitions_def=monthly_partitions)
def check_batch_drift(
    context: AssetCheckExecutionContext, drift_report: dict
) -> AssetCheckResult:
    """Raises a Dagster warning if any numeric feature exceeds PSI > 0.05."""
    drifted = drift_report["drifted_features"]
    max_psi = drift_report["max_psi"]
    passed = len(drifted) == 0

    return AssetCheckResult(
        passed=passed,
        severity=AssetCheckSeverity.WARN,
        metadata={
            "max_psi": max_psi,
            "drifted_features": ", ".join(drifted) if drifted else "None",
            "overtime_psi": drift_report["feature_metrics"]
            .get("overtime_hours_per_week", {})
            .get("psi", 0.0),
        },
    )


@asset
def trained_model(context: AssetExecutionContext) -> dict:
    """Trains time-ordered LightGBM model (01-07 train, 08-09 val) and registers in MLflow."""
    result = train_and_log(n_estimators=200, learning_rate=0.05, num_leaves=31)
    context.log.info(f"Logged MLflow run {result['run_id']}: {result['metrics']}")
    return result


defs = Definitions(
    assets=[raw_batch, validated_batch, drift_report, trained_model],
    asset_checks=[check_raw_batch_contract, check_batch_drift],
)
