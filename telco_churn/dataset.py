"""Dataset download, cleaning, and stratified train/test splitting."""

import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from telco_churn.config import (
    FEATURE_COLUMNS,
    ID_COL,
    PROCESSED_TEST_PATH,
    PROCESSED_TRAIN_PATH,
    RANDOM_STATE,
    RAW_DATASET_PATH,
    TARGET_COL,
    TEST_SIZE,
)

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)


def download_dataset(output_path: Path = RAW_DATASET_PATH, url: str = DATASET_URL) -> Path:
    """Download the raw Telco Customer Churn CSV if not already present."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not output_path.exists():
        urllib.request.urlretrieve(url, output_path)
    return output_path


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco Churn dataframe and normalize target/numeric types."""
    cleaned = df.copy()
    if ID_COL in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=[ID_COL])
        cleaned = cleaned.drop(columns=[ID_COL])

    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce").fillna(0.0)
    cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype(int)
    cleaned["tenure"] = cleaned["tenure"].astype(int)
    cleaned["MonthlyCharges"] = cleaned["MonthlyCharges"].astype(float)

    if TARGET_COL in cleaned.columns and not pd.api.types.is_numeric_dtype(cleaned[TARGET_COL]):
        cleaned[TARGET_COL] = cleaned[TARGET_COL].map({"Yes": 1, "No": 0}).astype(int)

    cols = [col for col in FEATURE_COLUMNS if col in cleaned.columns]
    if TARGET_COL in cleaned.columns:
        cols.append(TARGET_COL)
    cleaned = cleaned[cols]
    feature_cols_present = [col for col in FEATURE_COLUMNS if col in cleaned.columns]
    return cleaned.drop_duplicates(subset=feature_cols_present).reset_index(drop=True)


def prepare_data(
    raw_path: Path = RAW_DATASET_PATH,
    train_path: Path = PROCESSED_TRAIN_PATH,
    test_path: Path = PROCESSED_TEST_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run full data preparation: download, clean, split, and persist CSVs."""
    download_dataset(raw_path)
    raw_df = pd.read_csv(raw_path)
    cleaned_df = clean_dataset(raw_df)

    train_df, test_df = train_test_split(
        cleaned_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=cleaned_df[TARGET_COL],
    )

    train_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    return train_df, test_df


if __name__ == "__main__":
    train_df, test_df = prepare_data()
    print(f"Prepared train ({len(train_df)} rows) and test ({len(test_df)} rows) datasets.")
