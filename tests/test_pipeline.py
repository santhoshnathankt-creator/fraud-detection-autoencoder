"""Unit tests for autoencoder model, threshold calibration, prediction, and evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.autoencoder import FraudAutoencoder, load_autoencoder_checkpoint, save_autoencoder_checkpoint
from src.data_preprocessing import DataValidationError, prepare_unsupervised_splits, save_preprocessor
from src.evaluate import evaluate_predictions
from src.predict import FraudDetector, parse_single_transaction_json
from src.threshold import flag_anomalies, save_threshold_artifact, select_threshold
from src.train import TrainingConfig, train_autoencoder_model


def _make_synthetic_df(n_normal: int = 300, n_fraud: int = 30, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X_norm = rng.normal(0.0, 0.8, size=(n_normal, 6))
    X_fraud = rng.normal(5.5, 1.2, size=(n_fraud, 6))
    X = np.vstack([X_norm, X_fraud])
    y = np.array([0] * n_normal + [1] * n_fraud)
    cols = [f"F{i}" for i in range(6)]
    df = pd.DataFrame(X, columns=cols)
    df["Class"] = y
    return df


def test_autoencoder_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = FraudAutoencoder(input_dim=6, hidden_dims=(8, 4), latent_dim=2, dropout=0.0)
    x = np.random.default_rng(0).normal(size=(10, 6)).astype(np.float32)
    err_before, feat_before = model.reconstruction_errors(x)
    ckpt_path = save_autoencoder_checkpoint(model, tmp_path / "ae.pt", metadata={"epoch": 1})
    loaded, meta = load_autoencoder_checkpoint(ckpt_path)
    err_after, feat_after = loaded.reconstruction_errors(x)

    assert meta["epoch"] == 1
    assert np.allclose(err_before, err_after, atol=1e-6)
    assert np.allclose(feat_before, feat_after, atol=1e-6)


def test_threshold_selection_reproducible_and_valid() -> None:
    rng = np.random.default_rng(123)
    val_errors = rng.exponential(scale=0.5, size=1000)
    artifact = select_threshold(val_errors, strategy="p99")
    assert artifact.selected_name == "p99"
    assert 0.005 <= artifact.val_normal_flag_rate <= 0.015

    flags = flag_anomalies(val_errors, artifact.threshold)
    assert int(flags.sum()) == int(np.sum(val_errors > artifact.threshold))


def test_end_to_end_train_predict_and_explain(tmp_path: Path) -> None:
    df = _make_synthetic_df(n_normal=320, n_fraud=30)
    feature_names = [f"F{i}" for i in range(6)]
    prepared = prepare_unsupervised_splits(
        df, feature_names=feature_names, test_size=0.2, val_size=0.2, random_state=42
    )

    cfg = TrainingConfig(
        hidden_dims=(12, 6),
        latent_dim=3,
        dropout=0.0,
        batch_size=64,
        epochs=15,
        early_stopping_patience=5,
    )
    model, history = train_autoencoder_model(
        prepared.X_train_normal, prepared.X_val_normal, config=cfg, device="cpu"
    )
    assert len(history["train_loss"]) >= 1

    val_errors, _ = model.reconstruction_errors(prepared.X_val_normal)
    thr_art = select_threshold(val_errors, strategy="p99")

    model_dir = tmp_path / "saved"
    save_preprocessor(prepared.preprocessor, prepared.feature_names, model_dir)
    save_autoencoder_checkpoint(model, model_dir / "autoencoder.pt")
    save_threshold_artifact(thr_art, model_dir / "threshold.json")

    detector = FraudDetector.from_artifacts(model_dir=model_dir)
    # Test inference both WITH and WITHOUT Class column
    test_with_label = prepared.X_test_raw.copy()
    test_with_label["Class"] = prepared.y_test
    bundle_labeled = detector.predict(test_with_label)
    bundle_unlabeled = detector.predict(prepared.X_test_raw)

    assert np.allclose(
        bundle_labeled.results_df["reconstruction_error"],
        bundle_unlabeled.results_df["reconstruction_error"],
    )
    assert bundle_unlabeled.y_true is None
    assert bundle_labeled.y_true is not None

    metrics = evaluate_predictions(
        bundle_labeled.y_true,
        bundle_labeled.results_df["is_flagged"].to_numpy(),
        scores=bundle_labeled.results_df["reconstruction_error"].to_numpy(),
    )
    # Synthetic shifted fraud cluster should achieve strong recall
    assert metrics.recall >= 0.8
    assert metrics.tp >= 4

    explanation = detector.explain_transaction(bundle_labeled, row_index=0, top_k=4)
    assert len(explanation) == 4
    assert 0.0 < float(explanation["contribution_pct"].sum()) <= 100.01
    full_explanation = detector.explain_transaction(bundle_labeled, row_index=0, top_k=6)
    assert float(full_explanation["contribution_pct"].sum()) == pytest.approx(100.0, abs=1e-3)


def test_single_transaction_analysis_validation_and_label_exclusion() -> None:
    """Validate single-transaction analysis on real saved artifacts (normal, anomalous, completeness, zero label leakage)."""
    sample_path = Path("data/processed/sample_test.csv")
    if not (sample_path.exists() and Path("models/saved/autoencoder.pt").exists()):
        return

    detector = FraudDetector.from_artifacts("models/saved")
    sample_df = pd.read_csv(sample_path)

    # 1. Normal transaction from held-out sample
    normal_df = sample_df[sample_df["Class"] == 0]
    batch_normal = detector.predict(normal_df.head(50))
    clean_pos = int(batch_normal.results_df.sort_values("reconstruction_error").iloc[0]["transaction_id"])
    normal_row = normal_df.iloc[[clean_pos]]

    res_norm = detector.analyze_transaction(normal_row)
    assert res_norm.is_flagged is False
    assert res_norm.status_label == "Normal Transaction"
    assert res_norm.reconstruction_error <= res_norm.threshold
    assert res_norm.actual_class == 0

    # 2. Anomalous transaction from held-out sample
    fraud_df = sample_df[sample_df["Class"] == 1]
    batch_fraud = detector.predict(fraud_df)
    top_fraud_pos = int(batch_fraud.results_df.sort_values("reconstruction_error", ascending=False).iloc[0]["transaction_id"])
    fraud_row = fraud_df.iloc[[top_fraud_pos]]

    res_fraud = detector.analyze_transaction(fraud_row)
    assert res_fraud.is_flagged is True
    assert res_fraud.status_label == "Anomalous Transaction – Flagged for Review"
    assert res_fraud.reconstruction_error > res_fraud.threshold
    assert res_fraud.difference_above_threshold > 0
    assert res_fraud.actual_class == 1

    # 3. Verify Class label is never passed to model (score invariant to Class value or absence)
    fraud_no_label = fraud_row.drop(columns=["Class"])
    fraud_flipped_label = fraud_row.copy()
    fraud_flipped_label["Class"] = 0
    res_no_lbl = detector.analyze_transaction(fraud_no_label)
    res_flipped = detector.analyze_transaction(fraud_flipped_label)
    assert res_no_lbl.reconstruction_error == pytest.approx(res_fraud.reconstruction_error, abs=1e-6)
    assert res_flipped.reconstruction_error == pytest.approx(res_fraud.reconstruction_error, abs=1e-6)

    # 4. Verify reordered columns produce exact same output (feature ordering enforced)
    reversed_cols = list(reversed(detector.feature_names))
    res_reordered = detector.analyze_transaction(fraud_no_label[reversed_cols])
    assert res_reordered.reconstruction_error == pytest.approx(res_fraud.reconstruction_error, abs=1e-6)

    # 5. Verify Amount-only incomplete input is rejected without inventing V1-V28
    with pytest.raises(DataValidationError, match="Incomplete transaction record"):
        detector.analyze_transaction(pd.DataFrame([{"Amount": 120.0}]))

    with pytest.raises(DataValidationError, match="missing"):
        parse_single_transaction_json('{"Amount": 120.0}', expected_features=detector.feature_names)
