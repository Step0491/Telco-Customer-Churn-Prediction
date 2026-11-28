# Dataset Card — Telco Customer Churn

## Dataset Summary
* **Source:** Public IBM Telco Customer Churn dataset (`Telco-Customer-Churn.csv`).
* **Raw Size:** 7,043 rows, 21 columns.
* **Processed Size (after feature deduplication):** 7,003 rows (`5,602` train / `1,401` test, 80/20 stratified split on `Churn`).
* **Versioning:** Tracked via **DVC** (`dvc.yaml` -> stage `prepare`).

## Schema & Features
* **Demographics:** `gender`, `SeniorCitizen` (0/1), `Partner`, `Dependents`.
* **Account & Billing:** `tenure` (months $\ge 0$), `Contract` (`Month-to-month`, `One year`, `Two year`), `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges` ($> 0$), `TotalCharges` ($\ge 0$).
* **Subscribed Services:** `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`.
* **Target:** `Churn` (`Yes` -> `1`, `No` -> `0`).

## Preprocessing & Quality Checks
* `customerID` is used for deduplication and then removed to minimize personal data exposure.
* `TotalCharges` blank strings (corresponding to `tenure = 0`) are coerced to `0.0`.
* Exact feature duplicates across rows are removed before train/test splitting to prevent train/test leakage.
* Automated validation enforced via **Great Expectations** (`run_gx_validation`) and schema checks (`tests/test_validation.py`).
