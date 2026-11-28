"""Smoke tests for project configuration."""

from telco_churn.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    PROJ_ROOT,
)


def test_project_root_exists() -> None:
    """Verify that the resolved project root directory exists."""
    assert PROJ_ROOT.exists()
    assert (PROJ_ROOT / "pyproject.toml").is_file()


def test_feature_columns_consistency() -> None:
    """Ensure numeric and categorical feature lists are disjoint and complete."""
    assert set(NUMERIC_FEATURES).isdisjoint(set(CATEGORICAL_FEATURES))
    assert len(FEATURE_COLUMNS) == len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)
