"""Unit tests for dataset cleaning and preparation."""

import pandas as pd

from telco_churn.config import ID_COL, TARGET_COL
from telco_churn.dataset import clean_dataset


def _sample_raw_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "customerID": "0001-TEST",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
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
        "TotalCharges": "666.0",
        "Churn": "No",
    }
    row.update(overrides)
    return row


def test_clean_dataset_drops_id_and_parses_total_charges() -> None:
    """Verify customerID is dropped, blank TotalCharges becomes 0.0, and target is binary."""
    df = pd.DataFrame(
        [
            _sample_raw_row(customerID="A1", TotalCharges=" ", tenure=0, Churn="No"),
            _sample_raw_row(customerID="A2", TotalCharges="120.5", tenure=2, Churn="Yes"),
        ]
    )
    cleaned = clean_dataset(df)

    assert ID_COL not in cleaned.columns
    assert cleaned["TotalCharges"].tolist() == [0.0, 120.5]
    assert cleaned[TARGET_COL].tolist() == [0, 1]


def test_clean_dataset_deduplicates_customer_id() -> None:
    """Verify duplicate customerID rows are removed before dropping the identifier."""
    df = pd.DataFrame(
        [
            _sample_raw_row(customerID="DUP-1", tenure=12),
            _sample_raw_row(customerID="DUP-1", tenure=12),
            _sample_raw_row(customerID="UNIQ-2", tenure=24),
        ]
    )
    cleaned = clean_dataset(df)
    assert len(cleaned) == 2
