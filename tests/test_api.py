"""Integration tests for FastAPI endpoints and MCP server tools."""

import pytest
from fastapi.testclient import TestClient

from telco_churn.api.app import app
from telco_churn.mcp_server import get_model_summary, predict_customer_churn
from telco_churn.modeling.predict import DEFAULT_MODEL_PATH


def _sample_payload() -> dict[str, object]:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 92.5,
        "TotalCharges": 185.0,
    }


def test_health_and_metrics_endpoints() -> None:
    """Verify /health and /metrics endpoints respond with HTTP 200."""
    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"

        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "telco_churn_predictions_total" in metrics_res.text


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="Trained model not present")
def test_predict_rest_and_rpc_endpoints() -> None:
    """Verify /predict, /churn.predict, and /predict/batch return valid predictions."""
    payload = _sample_payload()
    with TestClient(app) as client:
        res_rest = client.post("/predict", json=payload)
        assert res_rest.status_code == 200
        body = res_rest.json()
        assert body["churn_prediction"] in (0, 1)
        assert 0.0 <= body["churn_probability"] <= 1.0

        res_rpc = client.post("/churn.predict", json=payload)
        assert res_rpc.status_code == 200
        assert res_rpc.json() == body

        res_batch = client.post("/predict/batch", json={"customers": [payload, payload]})
        assert res_batch.status_code == 200
        assert len(res_batch.json()["predictions"]) == 2


def test_predict_rejects_invalid_input() -> None:
    """Verify Pydantic validation rejects negative tenure with HTTP 422."""
    bad_payload = _sample_payload()
    bad_payload["tenure"] = -1
    with TestClient(app) as client:
        res = client.post("/predict", json=bad_payload)
        assert res.status_code == 422


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="Trained model not present")
def test_mcp_server_tools() -> None:
    """Verify MCP server tools return valid prediction and model summary."""
    pred = predict_customer_churn(_sample_payload())
    assert pred["churn_prediction"] in (0, 1)
    assert pred["churn_label"] in ("Yes", "No")

    summary = get_model_summary()
    assert "best_model" in summary
    assert "metrics" in summary
