"""Reusable prediction and feature-level explainability module."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from models.autoencoder import FraudAutoencoder, load_autoencoder_checkpoint
from src.data_preprocessing import (
    DataValidationError,
    LABEL_COLUMN,
    load_preprocessor,
    transform_for_inference,
)
from src.threshold import ThresholdArtifact, flag_anomalies, load_threshold_artifact

DEFAULT_MODEL_DIR = Path("models/saved")


@dataclass
class PredictionBundle:
    """Structured inference outputs with transaction scores, flags, and feature explanations."""

    results_df: pd.DataFrame
    feature_sq_errors: np.ndarray
    feature_names: list[str]
    threshold: float
    threshold_name: str
    y_true: np.ndarray | None
    X_raw: pd.DataFrame


@dataclass
class SingleTransactionResult:
    """Structured single-transaction Autoencoder analysis result."""

    amount: float | None
    reconstruction_error: float
    threshold: float
    difference_above_threshold: float
    error_to_threshold_ratio: float
    is_flagged: bool
    status_label: str
    x_scaled: np.ndarray
    x_reconstructed: np.ndarray
    feature_names: list[str]
    feature_contributions: pd.DataFrame
    actual_class: int | None = None
    actual_label: str | None = None


class FraudDetector:
    """Loaded autoencoder pipeline for scoring transactions and explaining anomalies."""

    def __init__(
        self,
        model: FraudAutoencoder,
        preprocessor: Any,
        feature_names: list[str],
        threshold_artifact: ThresholdArtifact,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.preprocessor = preprocessor
        self.feature_names = feature_names
        self.threshold_artifact = threshold_artifact
        self.device = device

    @classmethod
    def from_artifacts(
        cls,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        device: str = "cpu",
    ) -> "FraudDetector":
        """Load trained autoencoder, preprocessor, and threshold from disk."""
        base = Path(model_dir)
        model, _ = load_autoencoder_checkpoint(base / "autoencoder.pt", device=device)
        preprocessor, feature_names = load_preprocessor(base / "preprocessor.joblib")
        threshold_artifact = load_threshold_artifact(base / "threshold.json")
        return cls(
            model=model,
            preprocessor=preprocessor,
            feature_names=feature_names,
            threshold_artifact=threshold_artifact,
            device=device,
        )

    def predict(
        self,
        df: pd.DataFrame,
        threshold_override: float | None = None,
        top_k_features: int = 5,
        label_col: str = LABEL_COLUMN,
    ) -> PredictionBundle:
        """Score a transaction DataFrame and produce feature-level reconstruction evidence."""
        X_scaled, y_opt, X_raw = transform_for_inference(
            df,
            preprocessor=self.preprocessor,
            feature_names=self.feature_names,
            label_col=label_col,
        )

        errors, feat_sq_err = self.model.reconstruction_errors(X_scaled, device=self.device)
        threshold = (
            float(threshold_override)
            if threshold_override is not None
            else float(self.threshold_artifact.threshold)
        )
        flags = flag_anomalies(errors, threshold)
        distance = errors - threshold
        ratio = errors / max(threshold, 1e-12)

        top_features_summary = summarize_top_feature_errors(
            feat_sq_err, self.feature_names, top_k=top_k_features
        )

        results = pd.DataFrame(
            {
                "transaction_id": np.arange(len(errors)),
                "reconstruction_error": errors.astype(np.float64),
                "threshold": threshold,
                "distance_above_threshold": distance.astype(np.float64),
                "error_to_threshold_ratio": ratio.astype(np.float64),
                "is_flagged": flags,
                "decision": np.where(flags == 1, "Flagged", "Normal"),
                "top_contributing_features": top_features_summary,
            }
        )

        if "Time" in X_raw.columns:
            results.insert(1, "Time", X_raw["Time"].to_numpy())
        if "Amount" in X_raw.columns:
            insert_idx = 2 if "Time" in results.columns else 1
            results.insert(insert_idx, "Amount", X_raw["Amount"].to_numpy())

        y_true_arr: np.ndarray | None = None
        if y_opt is not None:
            y_true_arr = y_opt.to_numpy(dtype=np.int64)
            results["actual_class"] = y_true_arr
            results["actual_label"] = np.where(y_true_arr == 1, "Fraud", "Normal")

        return PredictionBundle(
            results_df=results,
            feature_sq_errors=feat_sq_err,
            feature_names=self.feature_names,
            threshold=threshold,
            threshold_name=self.threshold_artifact.selected_name,
            y_true=y_true_arr,
            X_raw=X_raw,
        )

    def explain_transaction(
        self,
        bundle: PredictionBundle,
        row_index: int,
        top_k: int = 10,
    ) -> pd.DataFrame:
        """Return detailed feature-level squared errors for one transaction."""
        if row_index < 0 or row_index >= len(bundle.results_df):
            raise IndexError(f"Transaction index {row_index} out of bounds.")

        row_errors = bundle.feature_sq_errors[row_index]
        total_sq = float(np.sum(row_errors))
        denom = total_sq if total_sq > 0 else 1.0

        order = np.argsort(row_errors)[::-1][:top_k]
        raw_row = bundle.X_raw.iloc[row_index]
        records = [
            {
                "feature": bundle.feature_names[idx],
                "squared_error": float(row_errors[idx]),
                "contribution_pct": float(100.0 * row_errors[idx] / denom),
                "raw_value": float(raw_row[bundle.feature_names[idx]]),
            }
            for idx in order
        ]
        return pd.DataFrame(records)

    def analyze_transaction(
        self,
        record_df: pd.DataFrame,
        threshold_override: float | None = None,
        top_k_features: int = 8,
        label_col: str = LABEL_COLUMN,
    ) -> SingleTransactionResult:
        """Validate and analyze a single transaction record with the trained Autoencoder.

        Ensures all expected features are present in exact training order, no missing/NaN
        values exist in manual single-record input, and any ``Class`` label is strictly
        excluded before preprocessing and reconstruction.
        """
        if len(record_df) != 1:
            raise DataValidationError(
                f"Single-transaction analysis requires exactly 1 row; got {len(record_df)}."
            )

        missing = [f for f in self.feature_names if f not in record_df.columns]
        if missing:
            preview = ", ".join(missing[:8])
            suffix = "..." if len(missing) > 8 else ""
            raise DataValidationError(
                f"Incomplete transaction record: missing {len(missing)} required feature(s) ({preview}{suffix}). "
                "Transaction Amount alone cannot fabricate PCA features (V1-V28)."
            )

        # Extract optional ground-truth label separately and strip from model features
        actual_class: int | None = None
        actual_label: str | None = None
        if label_col in record_df.columns and pd.notna(record_df[label_col].iloc[0]):
            actual_class = int(pd.to_numeric(record_df[label_col].iloc[0], errors="raise"))
            if actual_class not in (0, 1):
                raise DataValidationError(
                    f"Label column '{label_col}' must be 0 or 1; got {actual_class}."
                )
            actual_label = "Fraud" if actual_class == 1 else "Normal"

        # Build strictly ordered feature-only DataFrame (zero label leakage)
        model_df = record_df.loc[:, list(self.feature_names)].copy()
        assert label_col not in model_df.columns, "Label column leaked into Autoencoder input."

        for col in self.feature_names:
            val = pd.to_numeric(model_df[col], errors="coerce").iloc[0]
            if pd.isna(val) or not np.isfinite(float(val)):
                raise DataValidationError(
                    f"Feature '{col}' must be a finite numeric value; got {model_df[col].iloc[0]!r}."
                )
            model_df[col] = float(val)

        if "Amount" in model_df.columns and float(model_df["Amount"].iloc[0]) < 0:
            raise DataValidationError("Transaction Amount must be non-negative (>= 0).")

        X_scaled = self.preprocessor.transform(model_df).astype(np.float32)
        self.model.eval()
        self.model.to(self.device)
        with torch.no_grad():
            tensor_in = torch.from_numpy(X_scaled).to(self.device)
            recon_tensor = self.model(tensor_in)
            x_recon = recon_tensor.cpu().numpy()[0]

        x_in = X_scaled[0]
        sq_err = (x_in - x_recon) ** 2
        recon_error = float(np.mean(sq_err))

        threshold = (
            float(threshold_override)
            if threshold_override is not None
            else float(self.threshold_artifact.threshold)
        )
        is_flagged = bool(recon_error > threshold)
        diff = recon_error - threshold
        ratio = recon_error / max(threshold, 1e-12)
        status_label = (
            "Anomalous Transaction – Flagged for Review"
            if is_flagged
            else "Normal Transaction"
        )

        total_sq = float(np.sum(sq_err))
        denom = total_sq if total_sq > 0 else 1.0
        order = np.argsort(sq_err)[::-1][: min(top_k_features, len(self.feature_names))]
        contributions = pd.DataFrame(
            [
                {
                    "feature": self.feature_names[idx],
                    "squared_error": float(sq_err[idx]),
                    "contribution_pct": float(100.0 * sq_err[idx] / denom),
                    "raw_value": float(model_df[self.feature_names[idx]].iloc[0]),
                }
                for idx in order
            ]
        )

        amount_val = float(model_df["Amount"].iloc[0]) if "Amount" in model_df.columns else None

        return SingleTransactionResult(
            amount=amount_val,
            reconstruction_error=recon_error,
            threshold=threshold,
            difference_above_threshold=diff,
            error_to_threshold_ratio=ratio,
            is_flagged=is_flagged,
            status_label=status_label,
            x_scaled=x_in,
            x_reconstructed=x_recon,
            feature_names=list(self.feature_names),
            feature_contributions=contributions,
            actual_class=actual_class,
            actual_label=actual_label,
        )


def parse_single_transaction_json(
    raw_json: str,
    expected_features: Sequence[str],
    amount_override: float | None = None,
) -> pd.DataFrame:
    """Parse and validate a single transaction JSON record without inventing missing PCA values."""
    text = raw_json.strip()
    if not text:
        raise DataValidationError(
            "No complete transaction record was provided. Enter a complete JSON record "
            "with V1-V28 and Amount, or use Mode B: Sample Transaction Testing."
        )

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DataValidationError(f"Invalid JSON format: {exc}") from exc

    if isinstance(payload, list):
        if len(payload) != 1:
            raise DataValidationError("JSON list must contain exactly 1 transaction object.")
        payload = payload[0]

    if not isinstance(payload, dict):
        raise DataValidationError("Transaction record must be a JSON object mapping feature names to numbers.")

    cleaned = {str(k).strip(): v for k, v in payload.items()}
    if amount_override is not None:
        cleaned["Amount"] = float(amount_override)

    missing = [f for f in expected_features if f not in cleaned]
    if missing:
        preview = ", ".join(missing[:8])
        suffix = "..." if len(missing) > 8 else ""
        raise DataValidationError(
            f"Transaction record is missing {len(missing)} required feature(s): {preview}{suffix}. "
            "Missing PCA features cannot be invented from Amount alone."
        )

    return pd.DataFrame([cleaned])


def summarize_top_feature_errors(
    feature_sq_errors: np.ndarray,
    feature_names: list[str],
    top_k: int = 3,
) -> list[str]:
    """Generate concise top-contributing-feature strings for tabular display."""
    if feature_sq_errors.shape[0] == 0:
        return []

    k = min(top_k, len(feature_names))
    row_sums = np.sum(feature_sq_errors, axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)
    top_indices = np.argsort(feature_sq_errors, axis=1)[:, ::-1][:, :k]

    summaries: list[str] = []
    for i, idxs in enumerate(top_indices):
        parts = []
        for idx in idxs:
            pct = 100.0 * feature_sq_errors[i, idx] / row_sums[i, 0]
            parts.append(f"{feature_names[idx]} ({pct:.1f}%)")
        summaries.append(", ".join(parts))
    return summaries


def predict_transactions(
    df: pd.DataFrame,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    threshold_override: float | None = None,
    top_k_features: int = 5,
    device: str = "cpu",
) -> PredictionBundle:
    """Functional wrapper to score a transaction DataFrame from saved artifacts."""
    detector = FraudDetector.from_artifacts(model_dir=model_dir, device=device)
    return detector.predict(
        df,
        threshold_override=threshold_override,
        top_k_features=top_k_features,
    )
