"""Tests for tabular data drift detection."""

import pandas as pd
import pytest

from telco_churn.config import PROCESSED_TEST_PATH, PROCESSED_TRAIN_PATH
from telco_churn.monitoring.drift import detect_tabular_drift


@pytest.mark.skipif(
    not PROCESSED_TRAIN_PATH.exists() or not PROCESSED_TEST_PATH.exists(),
    reason="Processed datasets not present",
)
def test_no_drift_between_stratified_splits() -> None:
    """Stratified train and test splits should not exhibit statistical drift."""
    train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
    test_df = pd.read_csv(PROCESSED_TEST_PATH)

    report = detect_tabular_drift(train_df, test_df)
    assert report["overall_drift"] is False
    assert report["drifted_count"] == 0


@pytest.mark.skipif(
    not PROCESSED_TRAIN_PATH.exists() or not PROCESSED_TEST_PATH.exists(),
    reason="Processed datasets not present",
)
def test_detects_simulated_numeric_drift() -> None:
    """Shifting MonthlyCharges significantly must trigger drift detection."""
    train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
    shifted_df = pd.read_csv(PROCESSED_TEST_PATH).copy()
    shifted_df["MonthlyCharges"] = shifted_df["MonthlyCharges"] * 2.5 + 30.0

    report = detect_tabular_drift(train_df, shifted_df)
    assert report["overall_drift"] is True
    assert "MonthlyCharges" in report["drifted_features"]
