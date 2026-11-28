"""Model Context Protocol (MCP) server exposing the Telco Churn model."""

import json
from typing import Any

import pandas as pd
from mcp.server.mcpserver import MCPServer

from telco_churn.api.schemas import CustomerFeatures
from telco_churn.config import REPORTS_DIR
from telco_churn.modeling.predict import DEFAULT_MODEL_PATH, load_model, predict_churn

mcp = MCPServer("telco-churn-mcp")


@mcp.tool()
def predict_customer_churn(customer: dict[str, Any]) -> dict[str, Any]:
    """Predict churn probability and label for a Telco customer profile.

    Args:
        customer: Dictionary containing the 19 Telco customer features
            (gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService,
            MultipleLines, InternetService, OnlineSecurity, OnlineBackup,
            DeviceProtection, TechSupport, StreamingTV, StreamingMovies,
            Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges).
    """
    validated = CustomerFeatures(**customer)
    model = load_model(DEFAULT_MODEL_PATH)
    df = pd.DataFrame([validated.model_dump()])
    return predict_churn(model, df)[0]


@mcp.tool()
def get_model_summary() -> dict[str, Any]:
    """Return champion model name, registry version, and test evaluation metrics."""
    metrics_path = REPORTS_DIR / "metrics.json"
    if not metrics_path.exists():
        return {"error": "Model metrics summary not found."}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    mcp.run()
