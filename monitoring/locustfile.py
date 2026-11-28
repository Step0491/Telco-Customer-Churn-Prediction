"""Locust load testing script for the Telco Churn FastAPI service."""

from locust import HttpUser, between, task


class ChurnApiUser(HttpUser):
    """Simulated client sending health and prediction requests."""

    wait_time = between(0.5, 2.0)

    @task(1)
    def check_health(self) -> None:
        """Query the /health endpoint."""
        self.client.get("/health")

    @task(4)
    def predict_churn(self) -> None:
        """Send a sample customer profile to /predict."""
        payload = {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 3,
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
            "MonthlyCharges": 89.9,
            "TotalCharges": 269.7,
        }
        self.client.post("/predict", json=payload)
