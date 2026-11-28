"""Tabular data drift detection using KS test (numeric) and Chi-Square (categorical)."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from telco_churn.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_TEST_PATH,
    PROCESSED_TRAIN_PATH,
    REPORTS_DIR,
)


def detect_tabular_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_val_threshold: float = 0.05,
) -> dict[str, Any]:
    """Compare reference and current feature distributions for statistical drift."""
    feature_reports: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []

    for col in NUMERIC_FEATURES:
        stat, p_val = ks_2samp(reference_df[col].dropna(), current_df[col].dropna())
        is_drift = bool(p_val < p_val_threshold)
        if is_drift:
            drifted_features.append(col)
        feature_reports[col] = {
            "test": "ks_2samp",
            "statistic": round(float(stat), 4),
            "p_value": round(float(p_val), 6),
            "drift_detected": is_drift,
        }

    for col in CATEGORICAL_FEATURES:
        ref_counts = reference_df[col].value_counts()
        cur_counts = current_df[col].value_counts()
        combined = pd.concat([ref_counts, cur_counts], axis=1).fillna(0)
        stat, p_val, _, _ = chi2_contingency(combined.T)
        is_drift = bool(p_val < p_val_threshold)
        if is_drift:
            drifted_features.append(col)
        feature_reports[col] = {
            "test": "chi2_contingency",
            "statistic": round(float(stat), 4),
            "p_value": round(float(p_val), 6),
            "drift_detected": is_drift,
        }

    return {
        "overall_drift": len(drifted_features) > 0,
        "drifted_count": len(drifted_features),
        "drifted_features": drifted_features,
        "p_val_threshold": p_val_threshold,
        "features": feature_reports,
    }


def run_drift_check(
    reference_path: Path = PROCESSED_TRAIN_PATH,
    current_path: Path = PROCESSED_TEST_PATH,
    output_path: Path = REPORTS_DIR / "drift_report.json",
) -> dict[str, Any]:
    """Run drift detection between reference (train) and current (test/prod) data."""
    ref_df = pd.read_csv(reference_path)
    cur_df = pd.read_csv(current_path)
    report = detect_tabular_drift(ref_df, cur_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_drift_check()
    output = {
        "overall_drift": summary["overall_drift"],
        "drifted": summary["drifted_features"],
    }
    print(json.dumps(output, indent=2))
