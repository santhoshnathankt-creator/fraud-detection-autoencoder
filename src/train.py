"""Training pipeline for the unsupervised Fraud Detection Autoencoder."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.autoencoder import FraudAutoencoder, save_autoencoder_checkpoint
from src.data_preprocessing import (
    DEFAULT_RANDOM_STATE,
    LABEL_COLUMN,
    PreparedDataset,
    load_and_validate_csv,
    prepare_unsupervised_splits,
    resolve_creditcard_features,
    save_preprocessor,
)
from src.evaluate import (
    evaluate_predictions,
    evaluate_threshold_tradeoffs,
    metrics_to_dict,
    save_evaluation_json,
)
from src.threshold import save_threshold_artifact, select_threshold

DEFAULT_RAW_DATA_PATH = Path("data/raw/creditcard.csv")
DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_SAVED_DIR = Path("models/saved")
DEFAULT_REPORTS_DIR = Path("reports")


@dataclass
class TrainingConfig:
    """Hyperparameters and paths for reproducible autoencoder training."""

    data_path: Path = DEFAULT_RAW_DATA_PATH
    model_dir: Path = DEFAULT_SAVED_DIR
    processed_dir: Path = DEFAULT_PROCESSED_DIR
    reports_dir: Path = DEFAULT_REPORTS_DIR
    scaler_type: str = "robust"
    hidden_dims: tuple[int, ...] = (24, 12)
    latent_dim: int = 6
    dropout: float = 0.1
    batch_size: int = 512
    epochs: int = 35
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    early_stopping_patience: int = 6
    threshold_strategy: str = "p99"
    random_state: int = DEFAULT_RANDOM_STATE


def set_reproducible_seeds(seed: int = DEFAULT_RANDOM_STATE) -> None:
    """Fix Python, NumPy, and PyTorch seeds for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def acquire_creditcard_dataset(
    target_path: str | Path = DEFAULT_RAW_DATA_PATH,
) -> Path:
    """Download the ULB Credit Card Fraud Detection dataset via OpenML if absent."""
    path = Path(target_path)
    if path.exists() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    from sklearn.datasets import fetch_openml

    print("Downloading Credit Card Fraud dataset from OpenML (data_id=1597)...")
    bunch = fetch_openml(data_id=1597, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    if LABEL_COLUMN in df.columns:
        df[LABEL_COLUMN] = pd.to_numeric(df[LABEL_COLUMN], errors="raise").astype(int)
    df.to_csv(path, index=False)
    print(f"Saved dataset to {path} ({len(df):,} rows, {df.shape[1]} columns).")
    return path


def train_autoencoder_model(
    X_train_normal: np.ndarray,
    X_val_normal: np.ndarray,
    config: TrainingConfig,
    device: str = "cpu",
) -> tuple[FraudAutoencoder, dict[str, list[float]]]:
    """Train FraudAutoencoder exclusively on normal transactions."""
    set_reproducible_seeds(config.random_state)

    input_dim = X_train_normal.shape[1]
    model = FraudAutoencoder(
        input_dim=input_dim,
        hidden_dims=config.hidden_dims,
        latent_dim=config.latent_dim,
        dropout=config.dropout,
    ).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_normal)),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.random_state),
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val_normal)),
        batch_size=2048,
        shuffle=False,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    patience_counter = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(batch_x)
            train_count += len(batch_x)

        train_loss = train_loss_sum / max(train_count, 1)

        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for (batch_x,) in val_loader:
                batch_x = batch_x.to(device)
                recon = model(batch_x)
                loss = criterion(recon, batch_x)
                val_loss_sum += float(loss.item()) * len(batch_x)
                val_count += len(batch_x)

        val_loss = val_loss_sum / max(val_count, 1)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch {epoch:02d}/{config.epochs:02d} | "
            f"train_mse={train_loss:.6f} | val_normal_mse={val_loss:.6f}"
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


def export_demo_sample(
    prepared: PreparedDataset,
    output_path: Path,
    n_normal: int = 2400,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Path:
    """Export a compact stratified held-out sample CSV for quick Streamlit dashboard demos."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    test_df = prepared.X_test_raw.copy()
    test_df[LABEL_COLUMN] = prepared.y_test

    fraud_df = test_df[test_df[LABEL_COLUMN] == 1]
    normal_df = test_df[test_df[LABEL_COLUMN] == 0]
    n_sample_normal = min(n_normal, len(normal_df))
    normal_sample = normal_df.sample(n=n_sample_normal, random_state=random_state)

    sample_df = (
        pd.concat([fraud_df, normal_sample], axis=0)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )
    sample_df.to_csv(output_path, index=False)
    return output_path


def run_training_pipeline(config: TrainingConfig) -> dict[str, Any]:
    """Execute end-to-end unsupervised training, threshold calibration, and held-out eval."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running training on device: {device}")

    dataset_path = acquire_creditcard_dataset(config.data_path)
    expected = resolve_creditcard_features(dataset_path) if dataset_path.name == "creditcard.csv" else None
    df = load_and_validate_csv(
        dataset_path,
        expected_features=expected,
        require_label=True,
    )

    prepared = prepare_unsupervised_splits(
        df,
        feature_names=expected,
        scaler_type=config.scaler_type,
        random_state=config.random_state,
    )
    print(
        f"Dataset splits -> train_normal={prepared.summary['n_train_normal']:,}, "
        f"val_normal={prepared.summary['n_val_normal']:,}, "
        f"test_total={prepared.summary['n_test_total']:,} "
        f"(test_fraud={prepared.summary['n_test_fraud']:,})"
    )

    model, history = train_autoencoder_model(
        prepared.X_train_normal,
        prepared.X_val_normal,
        config=config,
        device=device,
    )

    # Compute validation errors strictly on normal validation set for threshold selection
    val_normal_errors, _ = model.reconstruction_errors(prepared.X_val_normal, device=device)
    threshold_artifact = select_threshold(
        val_normal_errors,
        strategy=config.threshold_strategy,
    )
    print(
        f"Selected threshold ({threshold_artifact.selected_name}): "
        f"{threshold_artifact.threshold:.6f} "
        f"(normal val flag rate={threshold_artifact.val_normal_flag_rate:.4%})"
    )

    # Save trained artifacts
    config.model_dir.mkdir(parents=True, exist_ok=True)
    save_preprocessor(prepared.preprocessor, prepared.feature_names, config.model_dir)
    save_autoencoder_checkpoint(
        model,
        config.model_dir / "autoencoder.pt",
        metadata={
            "feature_names": prepared.feature_names,
            "scaler_type": config.scaler_type,
            "random_state": config.random_state,
            "dataset_summary": prepared.summary,
            "history": history,
        },
    )
    save_threshold_artifact(threshold_artifact, config.model_dir / "threshold.json")

    with (config.model_dir / "training_history.json").open("w", encoding="utf-8") as fp:
        json.dump(history, fp, indent=2)

    # Save demo test subset for dashboard quick-load
    export_demo_sample(prepared, config.processed_dir / "sample_test.csv")

    # Held-out evaluation (test labels touched ONLY here)
    test_errors, _ = model.reconstruction_errors(prepared.X_test, device=device)
    y_pred = (test_errors > threshold_artifact.threshold).astype(np.int64)
    test_metrics = evaluate_predictions(
        prepared.y_test,
        y_pred,
        scores=test_errors,
        model_name="Autoencoder",
        threshold=threshold_artifact.threshold,
    )
    tradeoffs = evaluate_threshold_tradeoffs(
        prepared.y_test,
        test_errors,
        threshold_artifact.candidates,
    )

    eval_payload = {
        "dataset_summary": prepared.summary,
        "threshold": {
            "selected_name": threshold_artifact.selected_name,
            "selected_method": threshold_artifact.selected_method,
            "value": threshold_artifact.threshold,
            "val_normal_flag_rate": threshold_artifact.val_normal_flag_rate,
        },
        "test_metrics": metrics_to_dict(test_metrics),
        "threshold_tradeoffs": tradeoffs,
    }
    save_evaluation_json(eval_payload, config.reports_dir / "autoencoder_eval.json")
    print(
        f"Held-out Test -> Precision={test_metrics.precision:.4f}, "
        f"Recall={test_metrics.recall:.4f}, F1={test_metrics.f1:.4f}, "
        f"ROC-AUC={test_metrics.roc_auc:.4f}, PR-AUC={test_metrics.pr_auc:.4f}, "
        f"Caught={test_metrics.tp}/{test_metrics.actual_fraud}, "
        f"Flagged={test_metrics.flagged_count}/{test_metrics.total_transactions}"
    )
    return eval_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train unsupervised fraud autoencoder.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_RAW_DATA_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_SAVED_DIR)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threshold-strategy", type=str, default="p99")
    parser.add_argument("--scaler", type=str, default="robust", choices=["robust", "standard"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = TrainingConfig(
        data_path=args.data_path,
        model_dir=args.model_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        threshold_strategy=args.threshold_strategy,
        scaler_type=args.scaler,
    )
    run_training_pipeline(cfg)
