"""Pydantic request and response schemas for the Telco Churn API."""

from typing import Literal

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Input feature schema matching the trained Telco Churn pipeline."""

    gender: Literal["Male", "Female"] = Field(..., examples=["Female"])
    SeniorCitizen: Literal[0, 1] = Field(..., examples=[0])
    Partner: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    Dependents: Literal["Yes", "No"] = Field(..., examples=["No"])
    tenure: int = Field(..., ge=0, examples=[12])
    PhoneService: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(..., examples=["No"])
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(..., examples=["Fiber optic"])
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(..., examples=["Yes"])
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(..., examples=["Yes"])
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., examples=["Month-to-month"]
    )
    PaperlessBilling: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., examples=["Electronic check"])
    MonthlyCharges: float = Field(..., gt=0, examples=[85.5])
    TotalCharges: float = Field(..., ge=0, examples=[1026.0])


class PredictionResponse(BaseModel):
    """Single customer churn prediction output."""

    churn_prediction: Literal[0, 1]
    churn_label: Literal["Yes", "No"]
    churn_probability: float = Field(..., ge=0.0, le=1.0)


class BatchPredictionRequest(BaseModel):
    """Batch prediction payload."""

    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    """Batch prediction output."""

    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Service healthcheck payload."""

    status: str
    model_loaded: bool
