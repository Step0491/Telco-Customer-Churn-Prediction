"""Data quality, train/test integrity, and subgroup fairness tests."""

import pandas as pd
import pytest

from telco_churn.config import PROCESSED_TEST_PATH, PROCESSED_TRAIN_PATH
from telco_churn.modeling.predict import DEFAULT_MODEL_PATH, load_model
from telco_churn.validation import (
    evaluate_subgroup_fairness,
    run_gx_validation,
    validate_dataframe_schema,
    validate_train_test_integrity,
)


@pytest.mark.skipif(
    not PROCESSED_TRAIN_PATH.exists() or not PROCESSED_TEST_PATH.exists(),
    reason="Processed datasets not present",
)
def test_processed_datasets_pass_great_expectations() -> None:
    """Validate processed train and test splits with Great Expectations."""
    train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
    test_df = pd.read_csv(PROCESSED_TEST_PATH)

    assert run_gx_validation(train_df)["success"] is True
    assert run_gx_validation(test_df)["success"] is True


@pytest.mark.skipif(
    not PROCESSED_TRAIN_PATH.exists() or not PROCESSED_TEST_PATH.exists(),
    reason="Processed datasets not present",
)
def test_train_test_split_integrity() -> None:
    """Ensure stratified balance and zero exact feature leakage between splits."""
    train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
    test_df = pd.read_csv(PROCESSED_TEST_PATH)

    report = validate_train_test_integrity(train_df, test_df)
    assert report["passed"] is True
    assert report["feature_overlap_rows"] == 0


def test_schema_validation_catches_negative_tenure() -> None:
    """Verify schema validator rejects invalid negative tenure values."""
    bad_df = pd.DataFrame(
        [
            {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": -5,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 55.5,
                "TotalCharges": 666.0,
                "Churn": 0,
            }
        ]
    )
    report = validate_dataframe_schema(bad_df)
    assert report["passed"] is False
    assert any("tenure" in err for err in report["errors"])


@pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.exists() or not PROCESSED_TEST_PATH.exists(),
    reason="Trained model or test dataset not present",
)
def test_subgroup_fairness_auc_threshold() -> None:
    """Verify ROC-AUC across gender subgroups meets minimum quality threshold."""
    model = load_model()
    test_df = pd.read_csv(PROCESSED_TEST_PATH)
    fairness = evaluate_subgroup_fairness(model, test_df, group_col="gender")

    assert set(fairness.keys()) == {"Female", "Male"}
    for metrics in fairness.values():
        assert metrics["roc_auc"] >= 0.80
