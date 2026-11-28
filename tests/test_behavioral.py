"""Behavioral and invariance tests for the trained churn model."""

import pandas as pd
import pytest

from telco_churn.modeling.predict import DEFAULT_MODEL_PATH, load_model, predict_churn


def _base_customer(**overrides: object) -> dict[str, object]:
    customer: dict[str, object] = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 60.0,
        "TotalCharges": 720.0,
    }
    customer.update(overrides)
    return customer


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="Trained model not present")
def test_directional_churn_risk_high_vs_low() -> None:
    """High-risk profile (short tenure, month-to-month, fiber) must score higher than loyal."""
    model = load_model()
    high_risk = _base_customer(
        tenure=1,
        Contract="Month-to-month",
        InternetService="Fiber optic",
        MonthlyCharges=95.0,
        TotalCharges=95.0,
    )
    low_risk = _base_customer(
        tenure=65,
        Contract="Two year",
        InternetService="DSL",
        OnlineSecurity="Yes",
        TechSupport="Yes",
        MonthlyCharges=35.0,
        TotalCharges=2275.0,
    )
    preds = predict_churn(model, pd.DataFrame([high_risk, low_risk]))
    assert preds[0]["churn_probability"] > preds[1]["churn_probability"]
    assert preds[0]["churn_prediction"] == 1
    assert preds[1]["churn_prediction"] == 0


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="Trained model not present")
@pytest.mark.parametrize("gender", ["Male", "Female"])
@pytest.mark.parametrize("senior", [0, 1])
def test_prediction_output_schema_across_subgroups(gender: str, senior: int) -> None:
    """Model must return valid probability and binary label across demographic subgroups."""
    model = load_model()
    df = pd.DataFrame([_base_customer(gender=gender, SeniorCitizen=senior)])
    result = predict_churn(model, df)[0]
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["churn_prediction"] in (0, 1)
    assert result["churn_label"] in ("Yes", "No")
