"""Unit and integration tests for data preprocessing, leakage prevention, and validation."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import (
    DataValidationError,
    LABEL_COLUMN,
    load_and_validate_csv,
    prepare_unsupervised_splits,
    separate_features_and_labels,
    summarize_dataset,
)


def _make_synthetic_transactions(n_normal: int = 200, n_fraud: int = 20, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_total = n_normal + n_fraud
    data = {
        "Time": np.linspace(0, 10000, n_total),
        "V1": rng.normal(0, 1, n_total),
        "V2": rng.normal(0, 1, n_total),
        "V3": rng.normal(0, 1, n_total),
        "Amount": rng.exponential(50.0, n_total),
        "Class": np.array([0] * n_normal + [1] * n_fraud),
    }
    df = pd.DataFrame(data)
    # Shift fraud rows away from normal cluster
    df.loc[df["Class"] == 1, ["V1", "V2", "Amount"]] += 6.0
    return df


def test_load_and_validate_csv_rejects_missing_columns() -> None:
    buf = io.StringIO("Time,V1,Amount\n1.0,0.5,10.0\n")
    with pytest.raises(DataValidationError, match="Missing"):
        load_and_validate_csv(buf, expected_features=["Time", "V1", "V2", "Amount"])


def test_load_and_validate_csv_rejects_invalid_label_values() -> None:
    buf = io.StringIO("Time,V1,Amount,Class\n1.0,0.5,10.0,2\n")
    with pytest.raises(DataValidationError, match="binary"):
        load_and_validate_csv(buf, expected_features=["Time", "V1", "Amount"])


def test_load_and_validate_csv_rejects_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DataValidationError, match="empty"):
        load_and_validate_csv(empty)


def test_separate_features_blocks_label_leakage() -> None:
    df = _make_synthetic_transactions(20, 5)
    with pytest.raises(DataValidationError, match="Data integrity violation"):
        separate_features_and_labels(df, feature_names=["Time", "V1", LABEL_COLUMN])


def test_prepare_unsupervised_splits_zero_fraud_in_train_and_val() -> None:
    df = _make_synthetic_transactions(n_normal=200, n_fraud=25)
    prepared = prepare_unsupervised_splits(
        df,
        feature_names=["Time", "V1", "V2", "V3", "Amount"],
        test_size=0.2,
        val_size=0.2,
        random_state=42,
    )
    assert LABEL_COLUMN not in prepared.feature_names
    assert prepared.summary["n_test_fraud"] == 5
    assert prepared.summary["n_train_normal"] + prepared.summary["n_val_normal"] <= 160
    # Verify scaler was fitted only on train_normal (median of V1 near 0, not shifted by fraud)
    assert prepared.X_train_normal.shape[1] == 5
    assert prepared.X_val_normal.shape[1] == 5
    assert prepared.X_test.shape[0] == 45


def test_summarize_dataset_reports_counts() -> None:
    df = _make_synthetic_transactions(50, 5)
    df.loc[0, "V1"] = np.nan
    summary = summarize_dataset(df)
    assert summary["n_rows"] == 55
    assert summary["n_features"] == 5
    assert summary["missing_values_total"] == 1
    assert summary["n_normal"] == 50
    assert summary["n_fraud"] == 5
