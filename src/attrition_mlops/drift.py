import pathlib

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

# Evidently v0.7+ / v0.6 compatible import
try:
    from evidently import Report
    from evidently.presets import DataDriftPreset
except ImportError:
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

from attrition_mlops.contract import NUMERIC


def compute_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Calculates Population Stability Index (PSI) between baseline and current series."""
    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(expected.dropna(), quantiles))
    if len(bin_edges) < 3:
        return 0.0

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts = np.histogram(expected.dropna(), bins=bin_edges)[0]
    act_counts = np.histogram(actual.dropna(), bins=bin_edges)[0]

    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-6, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-6, None)

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_numeric_drift(
    reference_df: pd.DataFrame, current_df: pd.DataFrame, psi_threshold: float = 0.05
) -> dict:
    """Computes PSI and KS p-values across numeric columns."""
    metrics = {}
    drifted_features = []

    for col in NUMERIC:
        psi = compute_psi(reference_df[col], current_df[col])
        ks_stat, ks_pval = ks_2samp(reference_df[col], current_df[col])
        metrics[col] = {
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pval": round(float(ks_pval), 6),
        }
        if psi > psi_threshold:
            drifted_features.append(col)

    max_psi = max((m["psi"] for m in metrics.values()), default=0.0)
    return {
        "max_psi": max_psi,
        "drifted_features": drifted_features,
        "feature_metrics": metrics,
    }


def save_evidently_report(
    reference_df: pd.DataFrame, current_df: pd.DataFrame, output_path: pathlib.Path
) -> None:
    """Generates and saves an interactive Evidently Data Drift HTML report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = Report(metrics=[DataDriftPreset()])
    result = report.run(reference_data=reference_df, current_data=current_df)
    # Handle both Evidently 0.7+ (result.save_html) and 0.6 (report.save_html)
    if hasattr(result, "save_html"):
        result.save_html(str(output_path))
    else:
        report.save_html(str(output_path))
