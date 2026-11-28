# Model Card — Telco Customer Churn Classifier

## Model Details
* **Name:** `telco-churn-model` (alias `@champion` in MLflow Model Registry)
* **Architecture:** `scikit-learn` `Pipeline` (`ColumnTransformer` preprocessing + `GradientBoostingClassifier`)
* **Training Framework:** `scikit-learn`, tracked via **MLflow 3.x** (`sqlite:///mlflow.db`) and **DVC**
* **Input Features:** 19 customer profile, service, and billing features (`customerID` excluded)
* **Output:** Binary prediction (`0` = No Churn, `1` = Churn) and probability $p \in [0, 1]$

## Intended Use
* **Primary Use:** Support marketing and customer retention teams by scoring monthly churn risk for telecom subscribers.
* **Out-of-Scope Use:** Automated contract termination or punitive pricing without human review.

## Evaluation Metrics (Hold-out Test Set, n = 1,401)
Measured on the latest reproducible DVC run (`reports/metrics.json`):
* **ROC-AUC:** `0.8391`
* **Accuracy:** `0.8073`
* **Precision:** `0.6572`
* **Recall:** `0.5649`
* **F1-score:** `0.6076`

## Fairness, Privacy & AI Act
* **Fairness:** Evaluated across `gender` (`Male` vs `Female`) and `SeniorCitizen` subgroups via automated tests (`tests/test_validation.py`), maintaining `ROC-AUC >= 0.80` across subgroups.
* **Privacy (GDPR):** Direct customer identifiers (`customerID`) are dropped during preprocessing.
* **EU AI Act:** **Minimal Risk** (commercial retention decision support).

## Limitations
* Trained on historical static snapshots; performance may degrade if pricing plans or market competition shift (*data/concept drift*), mitigated by production drift monitoring (Alibi Detect).
