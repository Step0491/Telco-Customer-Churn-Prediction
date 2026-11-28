"""Model loading and inference helpers."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from telco_churn.config import FEATURE_COLUMNS, MODELS_DIR

DEFAULT_MODEL_PATH = MODELS_DIR / "model.joblib"


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
    """Load a persisted scikit-learn pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}")
    return joblib.load(model_path)


def predict_churn(model: Any, records: pd.DataFrame) -> list[dict[str, Any]]:
    """Run churn inference on a dataframe and return structured predictions."""
    features = records[FEATURE_COLUMNS]
    preds = model.predict(features)
    probs = model.predict_proba(features)[:, 1]

    results: list[dict[str, Any]] = []
    for pred, prob in zip(preds, probs):
        pred_int = int(pred)
        results.append(
            {
                "churn_prediction": pred_int,
                "churn_label": "Yes" if pred_int == 1 else "No",
                "churn_probability": round(float(prob), 4),
            }
        )
    return results
