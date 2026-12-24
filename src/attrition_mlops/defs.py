import pathlib

import pandas as pd
import pandera.pandas as pa
from dagster import (
    AssetCheckExecutionContext,
    AssetCheckResult,
    AssetExecutionContext,
    Definitions,
    StaticPartitionsDefinition,
    asset,
    asset_check,
)

from attrition_mlops.contract import validate

# Explicitly define all 12 simulated months
monthly_partitions = StaticPartitionsDefinition([f"2026-{m:02d}" for m in range(1, 13)])


@asset(partitions_def=monthly_partitions)
def raw_batch(context: AssetExecutionContext) -> pd.DataFrame:
    """Loads a single monthly parquet batch based on the partition key."""
    month_key = context.partition_key  # e.g., '2026-01'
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


defs = Definitions(
    assets=[raw_batch],
    asset_checks=[check_raw_batch_contract],
)
