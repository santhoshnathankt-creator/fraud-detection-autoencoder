"""Compare Autoencoder against Isolation Forest and One-Class SVM under identical label discipline."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from models.autoencoder import load_autoencoder_checkpoint
from src.data_preprocessing import (
    DEFAULT_RANDOM_STATE,
    load_and_validate_csv,
    prepare_unsupervised_splits,
    resolve_creditcard_features,
)
from src.evaluate import evaluate_predictions, metrics_to_dict, save_evaluation_json
from src.threshold import load_threshold_artifact
from src.train import DEFAULT_RAW_DATA_PATH, DEFAULT_REPORTS_DIR, DEFAULT_SAVED_DIR


def run_model_comparison(
    data_path: Path = DEFAULT_RAW_DATA_PATH,
    model_dir: Path = DEFAULT_SAVED_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    ocsvm_max_train_samples: int = 20000,
    normal_val_percentile: float = 99.0,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Evaluate Autoencoder, Isolation Forest, and One-Class SVM on the exact same held-out test set.

    All models are trained strictly on normal training transactions (Class == 0) and
    thresholds are calibrated on normal validation transactions only.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    expected = resolve_creditcard_features(data_path) if data_path.name == "creditcard.csv" else None
    df = load_and_validate_csv(data_path, expected_features=expected, require_label=True)

    prepared = prepare_unsupervised_splits(
        df,
        feature_names=expected,
        scaler_type="robust",
        random_state=random_state,
    )

    results: list[dict[str, Any]] = []

    # 1. Saved Autoencoder
    t0 = time.perf_counter()
    ae_model, _ = load_autoencoder_checkpoint(model_dir / "autoencoder.pt", device=device)
    ae_thr_artifact = load_threshold_artifact(model_dir / "threshold.json")
    ae_test_scores, _ = ae_model.reconstruction_errors(prepared.X_test, device=device)
    ae_preds = (ae_test_scores > ae_thr_artifact.threshold).astype(np.int64)
    ae_time = time.perf_counter() - t0
    ae_metrics = evaluate_predictions(
        prepared.y_test,
        ae_preds,
        scores=ae_test_scores,
        model_name="Autoencoder",
        threshold=ae_thr_artifact.threshold,
    )
    ae_row = metrics_to_dict(ae_metrics)
    ae_row["notes"] = f"PyTorch AE ({ae_thr_artifact.selected_name} normal val threshold)"
    ae_row["eval_seconds"] = round(ae_time, 3)
    results.append(ae_row)

    # 2. Isolation Forest (trained strictly on normal training transactions)
    t0 = time.perf_counter()
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.01,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(prepared.X_train_normal)
    # Negate decision_function so higher score = more anomalous
    iso_val_scores = -iso.decision_function(prepared.X_val_normal)
    iso_thr = float(np.percentile(iso_val_scores, normal_val_percentile))
    iso_test_scores = -iso.decision_function(prepared.X_test)
    iso_preds = (iso_test_scores > iso_thr).astype(np.int64)
    iso_time = time.perf_counter() - t0
    iso_metrics = evaluate_predictions(
        prepared.y_test,
        iso_preds,
        scores=iso_test_scores,
        model_name="Isolation Forest",
        threshold=iso_thr,
    )
    iso_row = metrics_to_dict(iso_metrics)
    iso_row["notes"] = f"200 trees, fit on {len(prepared.X_train_normal):,} normal rows; p{normal_val_percentile:g} val thr"
    iso_row["train_eval_seconds"] = round(iso_time, 3)
    results.append(iso_row)

    # 3. One-Class SVM (subsampled normal training set due to quadratic kernel scaling)
    t0 = time.perf_counter()
    rng = np.random.default_rng(random_state)
    n_train = len(prepared.X_train_normal)
    if n_train > ocsvm_max_train_samples:
        idx = rng.choice(n_train, size=ocsvm_max_train_samples, replace=False)
        X_ocsvm_train = prepared.X_train_normal[idx]
    else:
        X_ocsvm_train = prepared.X_train_normal

    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.01)
    ocsvm.fit(X_ocsvm_train)
    # Negate decision_function so higher score = more anomalous
    svm_val_scores = -ocsvm.decision_function(prepared.X_val_normal)
    svm_thr = float(np.percentile(svm_val_scores, normal_val_percentile))
    svm_test_scores = -ocsvm.decision_function(prepared.X_test)
    svm_preds = (svm_test_scores > svm_thr).astype(np.int64)
    svm_time = time.perf_counter() - t0
    svm_metrics = evaluate_predictions(
        prepared.y_test,
        svm_preds,
        scores=svm_test_scores,
        model_name="One-Class SVM",
        threshold=svm_thr,
    )
    svm_row = metrics_to_dict(svm_metrics)
    svm_row["notes"] = (
        f"RBF kernel (nu=0.01), fit on {len(X_ocsvm_train):,} normal rows; "
        f"p{normal_val_percentile:g} val thr"
    )
    svm_row["train_eval_seconds"] = round(svm_time, 3)
    results.append(svm_row)

    comparison_df = pd.DataFrame(results)
    reports_dir.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)

    payload = {
        "normal_val_percentile": normal_val_percentile,
        "n_train_normal": int(len(prepared.X_train_normal)),
        "n_val_normal": int(len(prepared.X_val_normal)),
        "n_test_total": int(len(prepared.X_test)),
        "n_test_fraud": int(np.sum(prepared.y_test == 1)),
        "models": results,
    }
    save_evaluation_json(payload, reports_dir / "model_comparison.json")

    print("\n=== Unsupervised Model Comparison (Held-Out Test Set) ===")
    cols = [
        "model_name",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "tp",
        "fp",
        "fn",
        "flagged_count",
    ]
    print(comparison_df[cols].to_string(index=False))
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare Autoencoder, Isolation Forest, One-Class SVM.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_RAW_DATA_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_SAVED_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--ocsvm-max-samples", type=int, default=20000)
    args = parser.parse_args()

    run_model_comparison(
        data_path=args.data_path,
        model_dir=args.model_dir,
        reports_dir=args.reports_dir,
        ocsvm_max_train_samples=args.ocsvm_max_samples,
    )
