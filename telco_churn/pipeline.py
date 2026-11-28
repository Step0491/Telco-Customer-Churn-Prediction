"""Prefect workflow orchestrating data preparation and model training."""

from typing import Any

from prefect import flow, task

from telco_churn.dataset import prepare_data
from telco_churn.modeling.train import train_and_register


@task(name="prepare-telco-data", retries=1)
def prepare_data_task() -> tuple[int, int]:
    """Download, clean, and split the Telco Churn dataset."""
    train_df, test_df = prepare_data()
    return len(train_df), len(test_df)


@task(name="train-and-register-model")
def train_model_task() -> dict[str, Any]:
    """Train candidate models, log to MLflow, and register @champion."""
    return train_and_register()


@flow(name="telco-churn-training-pipeline")
def telco_churn_pipeline() -> dict[str, Any]:
    """End-to-end reproducible ML training flow orchestrated by Prefect."""
    train_rows, test_rows = prepare_data_task()
    summary = train_model_task()
    return {
        "train_rows": train_rows,
        "test_rows": test_rows,
        "training_summary": summary,
    }


if __name__ == "__main__":
    output = telco_churn_pipeline()
    print(output)
