"""Data and model slice quality validation utilities."""

from typing import Any

import great_expectations as gx
import pandas as pd
from sklearn.metrics import recall_score, roc_auc_score

from telco_churn.config import FEATURE_COLUMNS, TARGET_COL

EXPECTED_CONTRACTS = {"Month-to-month", "One year", "Two year"}


def run_gx_validation(df: pd.DataFrame) -> dict[str, Any]:
    """Run Great Expectations data quality suite on a Telco Churn dataframe."""
    context = gx.get_context(mode="ephemeral")
    data_source = context.data_sources.add_pandas("telco_pandas")
    data_asset = data_source.add_dataframe_asset("telco_churn_df")
    batch_definition = data_asset.add_batch_definition_whole_dataframe("batch")
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})

    suite = context.suites.add(gx.ExpectationSuite(name="telco_churn_suite"))
    for col in FEATURE_COLUMNS:
        suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column=col))

    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(column="tenure", min_value=0)
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(column="MonthlyCharges", min_value=0)
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(column="TotalCharges", min_value=0)
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="Contract",
            value_set=list(EXPECTED_CONTRACTS),
        )
    )
    if TARGET_COL in df.columns:
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeInSet(
                column=TARGET_COL,
                value_set=[0, 1],
            )
        )

    result = batch.validate(suite)
    return {
        "success": bool(result.success),
        "statistics": result.statistics,
    }


def validate_dataframe_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Validate schema, missing values, and domain constraints on Telco Churn data."""
    errors: list[str] = []

    required = set(FEATURE_COLUMNS)
    missing_cols = required - set(df.columns)
    if missing_cols:
        errors.append(f"Missing columns: {sorted(missing_cols)}")
        return {"passed": False, "errors": errors}

    if df[FEATURE_COLUMNS].isna().any().any():
        null_cols = df[FEATURE_COLUMNS].columns[df[FEATURE_COLUMNS].isna().any()].tolist()
        errors.append(f"Null values found in columns: {null_cols}")

    if (df["tenure"] < 0).any():
        errors.append("Negative tenure values detected")
    if (df["MonthlyCharges"] <= 0).any():
        errors.append("Non-positive MonthlyCharges detected")
    if (df["TotalCharges"] < 0).any():
        errors.append("Negative TotalCharges detected")

    invalid_contracts = set(df["Contract"].unique()) - EXPECTED_CONTRACTS
    if invalid_contracts:
        errors.append(f"Unexpected Contract categories: {sorted(invalid_contracts)}")

    if TARGET_COL in df.columns and not set(df[TARGET_COL].unique()).issubset({0, 1}):
        errors.append("Target column contains values outside {0, 1}")

    return {"passed": len(errors) == 0, "errors": errors, "row_count": len(df)}


def validate_train_test_integrity(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_target_diff: float = 0.02,
) -> dict[str, Any]:
    """Check train/test target balance and ensure zero exact duplicate leakage."""
    train_rate = float(train_df[TARGET_COL].mean())
    test_rate = float(test_df[TARGET_COL].mean())
    rate_diff = abs(train_rate - test_rate)

    train_dedup = train_df[FEATURE_COLUMNS].drop_duplicates()
    test_dedup = test_df[FEATURE_COLUMNS].drop_duplicates()
    overlap = len(pd.merge(train_dedup, test_dedup, how="inner"))

    passed = rate_diff <= max_target_diff and overlap == 0
    return {
        "passed": passed,
        "train_positive_rate": round(train_rate, 4),
        "test_positive_rate": round(test_rate, 4),
        "rate_diff": round(rate_diff, 4),
        "feature_overlap_rows": overlap,
    }


def evaluate_subgroup_fairness(
    model: Any,
    test_df: pd.DataFrame,
    group_col: str = "gender",
) -> dict[str, dict[str, float]]:
    """Compute ROC-AUC and Recall across demographic subgroups."""
    results: dict[str, dict[str, float]] = {}
    for group_val, subset in test_df.groupby(group_col):
        X_sub = subset[FEATURE_COLUMNS]
        y_sub = subset[TARGET_COL]
        y_pred = model.predict(X_sub)
        y_prob = model.predict_proba(X_sub)[:, 1]
        results[str(group_val)] = {
            "count": int(len(subset)),
            "roc_auc": round(float(roc_auc_score(y_sub, y_prob)), 4),
            "recall": round(float(recall_score(y_sub, y_pred, zero_division=0)), 4),
        }
    return results
