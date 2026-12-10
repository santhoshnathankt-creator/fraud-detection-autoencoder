"""PyTorch Autoencoder architecture and checkpoint utilities for fraud detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn


class FraudAutoencoder(nn.Module):
    """Symmetric feed-forward autoencoder trained on normal transaction patterns."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (24, 12),
        latent_dim: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")

        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.latent_dim = int(latent_dim)
        self.dropout = float(dropout)

        encoder_layers: list[nn.Module] = []
        prev_dim = self.input_dim
        for h_dim in self.hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h_dim))
            encoder_layers.append(nn.ReLU())
            if self.dropout > 0:
                encoder_layers.append(nn.Dropout(self.dropout))
            prev_dim = h_dim
        encoder_layers.append(nn.Linear(prev_dim, self.latent_dim))
        encoder_layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers: list[nn.Module] = []
        prev_dim = self.latent_dim
        for h_dim in reversed(self.hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, h_dim))
            decoder_layers.append(nn.ReLU())
            if self.dropout > 0:
                decoder_layers.append(nn.Dropout(self.dropout))
            prev_dim = h_dim
        decoder_layers.append(nn.Linear(prev_dim, self.input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project input transactions into the compact latent space."""
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input transactions from latent representation."""
        latent = self.encoder(x)
        return self.decoder(latent)

    @torch.no_grad()
    def reconstruction_errors(
        self,
        x: np.ndarray | torch.Tensor,
        batch_size: int = 4096,
        device: str | torch.device = "cpu",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-sample MSE E(x) and per-feature squared error (x_i - x_hat_i)^2.

        Returns
        -------
        sample_mse:
            1D array of shape (n_samples,) matching E(x) = (1/n) * sum((x - x_hat)^2).
        feature_sq_error:
            2D array of shape (n_samples, n_features) for feature-level explainability.
        """
        self.eval()
        self.to(device)

        if isinstance(x, np.ndarray):
            tensor_x = torch.from_numpy(x.astype(np.float32, copy=False))
        else:
            tensor_x = x.float()

        n_samples = tensor_x.shape[0]
        if n_samples == 0:
            return np.empty(0, dtype=np.float32), np.empty((0, self.input_dim), dtype=np.float32)

        sample_errors: list[np.ndarray] = []
        feature_errors: list[np.ndarray] = []

        for start in range(0, n_samples, batch_size):
            batch = tensor_x[start : start + batch_size].to(device)
            recon = self.forward(batch)
            sq_err = (batch - recon) ** 2
            mse = sq_err.mean(dim=1)
            sample_errors.append(mse.cpu().numpy())
            feature_errors.append(sq_err.cpu().numpy())

        return np.concatenate(sample_errors, axis=0), np.concatenate(feature_errors, axis=0)

    def get_config(self) -> dict[str, Any]:
        """Return serializable architecture configuration."""
        return {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "latent_dim": self.latent_dim,
            "dropout": self.dropout,
        }


def save_autoencoder_checkpoint(
    model: FraudAutoencoder,
    checkpoint_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save model state dict, architecture config, and training metadata."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "config": model.get_config(),
        "metadata": metadata or {},
    }
    torch.save(payload, path)
    return path


def load_autoencoder_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[FraudAutoencoder, dict[str, Any]]:
    """Restore a trained FraudAutoencoder and its metadata from a checkpoint."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    payload = torch.load(path, map_location=device, weights_only=False)
    config = payload["config"]
    model = FraudAutoencoder(
        input_dim=config["input_dim"],
        hidden_dims=config["hidden_dims"],
        latent_dim=config["latent_dim"],
        dropout=config.get("dropout", 0.1),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload.get("metadata", {})
