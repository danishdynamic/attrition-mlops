import pandas as pd

from attrition_mlops.drift import evaluate_numeric_drift


def test_drift_detection_catches_month_10():
    ref = pd.concat(
        [pd.read_parquet(f"data/raw/2026-{m:02d}.parquet") for m in range(1, 7)],
        ignore_index=True,
    )
    month_07 = pd.read_parquet("data/raw/2026-07.parquet")
    month_10 = pd.read_parquet("data/raw/2026-10.parquet")

    res_07 = evaluate_numeric_drift(ref, month_07)
    res_10 = evaluate_numeric_drift(ref, month_10)

    assert res_07["drifted_features"] == []
    assert "overtime_hours_per_week" in res_10["drifted_features"]
