"""Data ingestion, validation, and leakage-safe preprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

LABEL_COLUMN = "Class"
DEFAULT_RANDOM_STATE = 42

# Standard ULB / Kaggle (with Time) and OpenML 1597 (without Time) schemas
CREDIT_CARD_CORE_FEATURES: tuple[str, ...] = (
    *(f"V{i}" for i in range(1, 29)),
    "Amount",
)
CREDIT_CARD_FEATURES: tuple[str, ...] = ("Time", *CREDIT_CARD_CORE_FEATURES)


def resolve_creditcard_features(csv_path: str | Path) -> tuple[str, ...]:
    """Return expected credit-card feature columns matching the CSV header (with or without Time)."""
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    header_clean = {str(col).strip() for col in header}
    if "Time" in header_clean:
        return CREDIT_CARD_FEATURES
    return CREDIT_CARD_CORE_FEATURES


class DataValidationError(ValueError):
    """Raised when uploaded or loaded transaction data fails schema validation."""


@dataclass
class PreparedDataset:
    """Container for leakage-safe train, normal-validation, and held-out test splits."""

    X_train_normal: np.ndarray
    X_val_normal: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_test_raw: pd.DataFrame
    feature_names: list[str]
    preprocessor: Pipeline
    summary: dict[str, Any]


def load_and_validate_csv(
    source: str | Path | BinaryIO,
    expected_features: Sequence[str] | None = None,
    label_col: str = LABEL_COLUMN,
    require_label: bool = False,
    allow_missing_values: bool = True,
) -> pd.DataFrame:
    """Load a transaction CSV and validate schema, types, and label integrity.

    Parameters
    ----------
    source:
        File path or file-like binary stream (e.g., Streamlit UploadedFile).
    expected_features:
        Required feature column names. If None, uses all numeric columns except ``label_col``.
    label_col:
        Name of the binary fraud label column (0 = normal, 1 = fraud).
    require_label:
        If True, raises ``DataValidationError`` when ``label_col`` is missing.
    allow_missing_values:
        If False, raises ``DataValidationError`` when any NaN/Inf values exist in features.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataValidationError(f"Dataset file not found: {path}")
        if path.stat().st_size == 0:
            raise DataValidationError(f"Dataset file is empty: {path}")

    try:
        df = pd.read_csv(source)
    except Exception as exc:  # noqa: BLE001
        raise DataValidationError(f"Failed to parse CSV file: {exc}") from exc

    if df.empty:
        raise DataValidationError("CSV file contains zero rows.")

    # Normalize accidental surrounding whitespace in column names
    df.columns = [str(col).strip() for col in df.columns]

    if require_label and label_col not in df.columns:
        raise DataValidationError(
            f"Required label column '{label_col}' is missing from the dataset."
        )

    if expected_features is not None:
        missing_cols = [col for col in expected_features if col not in df.columns]
        if missing_cols:
            preview = ", ".join(missing_cols[:8])
            suffix = "..." if len(missing_cols) > 8 else ""
            raise DataValidationError(
                f"Missing {len(missing_cols)} required feature column(s): {preview}{suffix}"
            )
        feature_cols = list(expected_features)
    else:
        feature_cols = [col for col in df.columns if col != label_col]
        if not feature_cols:
            raise DataValidationError("No feature columns found in dataset.")

    # Coerce feature columns to numeric and sanitize infinities
    cleaned = df.copy()
    for col in feature_cols:
        converted = pd.to_numeric(cleaned[col], errors="coerce")
        non_numeric_mask = converted.isna() & cleaned[col].notna()
        if non_numeric_mask.any():
            bad_count = int(non_numeric_mask.sum())
            if not allow_missing_values:
                raise DataValidationError(
                    f"Column '{col}' contains {bad_count} non-numeric value(s)."
                )
        cleaned[col] = converted

    cleaned[feature_cols] = cleaned[feature_cols].replace([np.inf, -np.inf], np.nan)

    if not allow_missing_values and cleaned[feature_cols].isna().any().any():
        bad_cols = cleaned[feature_cols].columns[cleaned[feature_cols].isna().any()].tolist()
        raise DataValidationError(
            f"Missing or invalid numeric values detected in columns: {', '.join(bad_cols[:8])}"
        )

    if label_col in cleaned.columns:
        label_series = pd.to_numeric(cleaned[label_col], errors="coerce")
        if label_series.isna().any():
            raise DataValidationError(
                f"Label column '{label_col}' contains missing or non-numeric values."
            )
        unique_vals = set(label_series.astype(int).unique())
        if not unique_vals.issubset({0, 1}):
            raise DataValidationError(
                f"Label column '{label_col}' must be binary (0 or 1); got {sorted(unique_vals)}."
            )
        cleaned[label_col] = label_series.astype(int)

    return cleaned


def summarize_dataset(df: pd.DataFrame, label_col: str = LABEL_COLUMN) -> dict[str, Any]:
    """Compute summary statistics for an ingested transaction DataFrame."""
    has_label = label_col in df.columns
    feature_cols = [col for col in df.columns if col != label_col]
    missing_per_col = df[feature_cols].isna().sum()
    missing_total = int(missing_per_col.sum())

    summary: dict[str, Any] = {
        "n_rows": int(len(df)),
        "n_features": int(len(feature_cols)),
        "feature_names": feature_cols,
        "missing_values_total": missing_total,
        "columns_with_missing": {
            col: int(cnt) for col, cnt in missing_per_col.items() if cnt > 0
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "has_label": has_label,
    }

    if has_label:
        n_fraud = int((df[label_col] == 1).sum())
        n_normal = int((df[label_col] == 0).sum())
        summary["n_normal"] = n_normal
        summary["n_fraud"] = n_fraud
        summary["fraud_rate"] = float(n_fraud / len(df)) if len(df) > 0 else 0.0

    return summary


def separate_features_and_labels(
    df: pd.DataFrame,
    feature_names: Sequence[str] | None = None,
    label_col: str = LABEL_COLUMN,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Strictly separate feature matrix X from optional label vector y."""
    if feature_names is None:
        selected = [col for col in df.columns if col != label_col]
    else:
        if label_col in feature_names:
            raise DataValidationError(
                f"Data integrity violation: '{label_col}' must never be in feature_names."
            )
        missing = [col for col in feature_names if col not in df.columns]
        if missing:
            raise DataValidationError(
                f"Missing required feature columns: {', '.join(missing[:8])}"
            )
        selected = list(feature_names)

    X = df[selected].copy()
    assert label_col not in X.columns, "Label column leaked into features."
    y = df[label_col].astype(int).copy() if label_col in df.columns else None
    return X, y


def build_preprocessor(scaler_type: str = "robust") -> Pipeline:
    """Create a scikit-learn preprocessing pipeline (median imputer + scaler)."""
    if scaler_type == "robust":
        scaler = RobustScaler()
    elif scaler_type == "standard":
        scaler = StandardScaler()
    else:
        raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Use 'robust' or 'standard'.")

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler),
        ]
    )


def prepare_unsupervised_splits(
    df: pd.DataFrame,
    feature_names: Sequence[str] | None = None,
    label_col: str = LABEL_COLUMN,
    test_size: float = 0.20,
    val_size: float = 0.20,
    scaler_type: str = "robust",
    random_state: int = DEFAULT_RANDOM_STATE,
) -> PreparedDataset:
    """Split data and fit preprocessing strictly on normal training transactions.

    Splitting strategy (zero fraud leakage):
    1. Stratified split of full dataset into ``train_val`` and held-out ``test`` (``test_size``).
    2. Stratified split of ``train_val`` into ``train_pool`` and ``val_pool``.
    3. Drop ALL fraud rows (``Class == 1``) from ``train_pool`` and ``val_pool`` so that
       both training and validation threshold selection observe ONLY normal transactions.
    4. Fit the preprocessing pipeline exclusively on ``X_train_normal`` and transform
       ``X_val_normal`` and ``X_test``.
    """
    if label_col not in df.columns:
        raise DataValidationError(
            f"Training/evaluation split requires label column '{label_col}' for held-out testing."
        )

    X_all, y_all = separate_features_and_labels(df, feature_names=feature_names, label_col=label_col)
    assert y_all is not None
    selected_features = list(X_all.columns)

    # Hold out stratified test set with natural class prevalence
    X_train_val, X_test_raw, y_train_val, y_test = train_test_split(
        X_all,
        y_all,
        test_size=test_size,
        stratify=y_all,
        random_state=random_state,
    )

    val_fraction_of_remaining = val_size / (1.0 - test_size)
    X_train_pool, X_val_pool, y_train_pool, y_val_pool = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_fraction_of_remaining,
        stratify=y_train_val,
        random_state=random_state,
    )

    # Strictly filter to normal transactions for training & threshold calibration
    train_normal_mask = y_train_pool == 0
    val_normal_mask = y_val_pool == 0

    X_train_normal_df = X_train_pool.loc[train_normal_mask]
    X_val_normal_df = X_val_pool.loc[val_normal_mask]

    if X_train_normal_df.empty or X_val_normal_df.empty:
        raise DataValidationError("Insufficient normal transactions for train/validation split.")

    # Verify zero fraud contamination
    assert int((y_train_pool.loc[train_normal_mask] == 1).sum()) == 0
    assert int((y_val_pool.loc[val_normal_mask] == 1).sum()) == 0

    preprocessor = build_preprocessor(scaler_type=scaler_type)
    X_train_normal = preprocessor.fit_transform(X_train_normal_df).astype(np.float32)
    X_val_normal = preprocessor.transform(X_val_normal_df).astype(np.float32)
    X_test = preprocessor.transform(X_test_raw).astype(np.float32)

    summary = summarize_dataset(df, label_col=label_col)
    summary.update(
        {
            "scaler_type": scaler_type,
            "random_state": random_state,
            "n_train_normal": int(len(X_train_normal)),
            "n_val_normal": int(len(X_val_normal)),
            "n_test_total": int(len(X_test)),
            "n_test_normal": int((y_test == 0).sum()),
            "n_test_fraud": int((y_test == 1).sum()),
            "n_train_val_fraud_excluded": int((y_train_val == 1).sum()),
        }
    )

    return PreparedDataset(
        X_train_normal=X_train_normal,
        X_val_normal=X_val_normal,
        X_test=X_test,
        y_test=y_test.to_numpy(dtype=np.int64),
        X_test_raw=X_test_raw.reset_index(drop=True),
        feature_names=selected_features,
        preprocessor=preprocessor,
        summary=summary,
    )


def transform_for_inference(
    df: pd.DataFrame,
    preprocessor: Pipeline,
    feature_names: Sequence[str],
    label_col: str = LABEL_COLUMN,
) -> tuple[np.ndarray, pd.Series | None, pd.DataFrame]:
    """Validate and transform incoming transactions using a fitted preprocessor."""
    X_raw, y_opt = separate_features_and_labels(
        df, feature_names=feature_names, label_col=label_col
    )
    X_scaled = preprocessor.transform(X_raw).astype(np.float32)
    return X_scaled, y_opt, X_raw.reset_index(drop=True)


def save_preprocessor(
    preprocessor: Pipeline,
    feature_names: Sequence[str],
    output_dir: str | Path,
) -> Path:
    """Persist fitted preprocessor and ordered feature schema."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    artifact_path = out / "preprocessor.joblib"
    joblib.dump(
        {"preprocessor": preprocessor, "feature_names": list(feature_names)},
        artifact_path,
    )
    return artifact_path


def load_preprocessor(artifact_path: str | Path) -> tuple[Pipeline, list[str]]:
    """Load persisted preprocessor and feature schema."""
    payload = joblib.load(artifact_path)
    return payload["preprocessor"], list(payload["feature_names"])
