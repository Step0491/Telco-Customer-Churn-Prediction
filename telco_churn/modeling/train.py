"""Model training, MLflow experiment tracking, and Model Registry promotion."""

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from telco_churn.config import (
    FEATURE_COLUMNS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    PROCESSED_TEST_PATH,
    PROCESSED_TRAIN_PATH,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
    REPORTS_DIR,
    TARGET_COL,
)
from telco_churn.dataset import prepare_data
from telco_churn.features import build_preprocessor
from telco_churn.plots import plot_confusion_matrix

DEFAULT_MODEL_PATH = MODELS_DIR / "model.joblib"
DEFAULT_METRICS_PATH = REPORTS_DIR / "metrics.json"


def get_candidate_models() -> dict[str, tuple[BaseEstimator, dict[str, Any]]]:
    """Return candidate scikit-learn classifiers and their logged hyperparameters."""
    return {
        "logistic_regression": (
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            {"model_type": "LogisticRegression", "max_iter": 1000, "class_weight": "balanced"},
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            {
                "model_type": "RandomForestClassifier",
                "n_estimators": 200,
                "max_depth": 10,
                "class_weight": "balanced",
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(
                n_estimators=150,
                max_depth=3,
                learning_rate=0.1,
                random_state=RANDOM_STATE,
            ),
            {
                "model_type": "GradientBoostingClassifier",
                "n_estimators": 150,
                "max_depth": 3,
                "learning_rate": 0.1,
            },
        ),
    }


def evaluate_predictions(
    y_true: pd.Series,
    y_pred: Any,
    y_prob: Any,
) -> dict[str, float]:
    """Compute binary classification metrics on hold-out data."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def train_and_register(
    train_path: Path = PROCESSED_TRAIN_PATH,
    test_path: Path = PROCESSED_TEST_PATH,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    metrics_output_path: Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any]:
    """Train candidate pipelines, track with MLflow, and promote best model as @champion."""
    if not train_path.exists() or not test_path.exists():
        prepare_data(train_path=train_path, test_path=test_path)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COL]

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    mlflow.config.enable_system_metrics_logging()

    best_name = ""
    best_auc = -1.0
    best_pipeline: Pipeline | None = None
    best_model_uri = ""
    best_metrics: dict[str, float] = {}

    for name, (estimator, params) in get_candidate_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        with mlflow.start_run(run_name=name, tags={"dataset": "telco-churn", "stage": "m2"}):
            mlflow.log_params(params)
            pipeline.fit(X_train, y_train)

            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            metrics = evaluate_predictions(y_test, y_pred, y_prob)
            mlflow.log_metrics(metrics)

            fig = plot_confusion_matrix(
                y_test.to_numpy(),
                y_pred,
                title=f"Confusion Matrix - {name}",
            )
            mlflow.log_figure(fig, "confusion_matrix.png")
            plt.close(fig)

            model_info = mlflow.sklearn.log_model(
                pipeline,
                name="churn-model",
                input_example=X_train.iloc[:5],
                skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
            )

            if metrics["roc_auc"] > best_auc:
                best_auc = metrics["roc_auc"]
                best_name = name
                best_pipeline = pipeline
                best_model_uri = model_info.model_uri
                best_metrics = metrics

    if best_pipeline is None:
        raise RuntimeError("No model was trained successfully.")

    registered = mlflow.register_model(model_uri=best_model_uri, name=REGISTERED_MODEL_NAME)
    client = MlflowClient()
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="champion",
        version=registered.version,
    )

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_output_path)

    summary = {
        "best_model": best_name,
        "registered_model": REGISTERED_MODEL_NAME,
        "version": str(registered.version),
        "alias": "champion",
        "metrics": best_metrics,
    }
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = train_and_register()
    print(json.dumps(result, indent=2))
