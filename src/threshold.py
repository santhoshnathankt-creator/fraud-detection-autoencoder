"""Reproducible anomaly threshold selection using normal validation errors only."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass
class ThresholdCandidate:
    """Summary of a candidate anomaly threshold evaluated on normal validation data."""

    name: str
    method: str
    value: float
    val_normal_flag_rate: float
    val_normal_flagged_count: int
    val_normal_total: int


@dataclass
class ThresholdArtifact:
    """Persisted threshold decision metadata."""

    selected_name: str
    selected_method: str
    threshold: float
    val_normal_flag_rate: float
    val_normal_stats: dict[str, float]
    candidates: list[dict[str, Any]]


def compute_normal_error_stats(val_normal_errors: np.ndarray) -> dict[str, float]:
    """Compute descriptive statistics for normal validation reconstruction errors."""
    arr = np.asarray(val_normal_errors, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("val_normal_errors cannot be empty.")
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    return {
        "count": float(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": median,
        "mad": mad,
        "min": float(np.min(arr)),
        "p90": float(np.percentile(arr, 90.0)),
        "p95": float(np.percentile(arr, 95.0)),
        "p97_5": float(np.percentile(arr, 97.5)),
        "p99": float(np.percentile(arr, 99.0)),
        "p99_5": float(np.percentile(arr, 99.5)),
        "max": float(np.max(arr)),
    }


def evaluate_threshold_candidates(
    val_normal_errors: np.ndarray,
    percentiles: Sequence[float] = (95.0, 97.5, 99.0, 99.5),
    std_multipliers: Sequence[float] = (2.0, 3.0),
) -> list[ThresholdCandidate]:
    """Evaluate candidate thresholds strictly on normal validation errors (no fraud labels)."""
    arr = np.asarray(val_normal_errors, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("val_normal_errors cannot be empty.")

    n_total = int(arr.size)
    candidates: list[ThresholdCandidate] = []

    for p in percentiles:
        val = float(np.percentile(arr, p))
        flagged = int(np.sum(arr > val))
        candidates.append(
            ThresholdCandidate(
                name=f"p{p:g}",
                method=f"{p:g}th percentile of normal validation MSE",
                value=val,
                val_normal_flag_rate=float(flagged / n_total),
                val_normal_flagged_count=flagged,
                val_normal_total=n_total,
            )
        )

    mean = float(np.mean(arr))
    std = float(np.std(arr))
    for k in std_multipliers:
        val = mean + float(k) * std
        flagged = int(np.sum(arr > val))
        candidates.append(
            ThresholdCandidate(
                name=f"mean+{k:g}std",
                method=f"Mean + {k:g}*Std of normal validation MSE",
                value=val,
                val_normal_flag_rate=float(flagged / n_total),
                val_normal_flagged_count=flagged,
                val_normal_total=n_total,
            )
        )

    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    robust_z_scale = 1.4826 * mad
    val_iqr_mad = median + 3.0 * robust_z_scale
    flagged_mad = int(np.sum(arr > val_iqr_mad))
    candidates.append(
        ThresholdCandidate(
            name="median+3mad",
            method="Median + 3*(1.4826*MAD) of normal validation MSE",
            value=val_iqr_mad,
            val_normal_flag_rate=float(flagged_mad / n_total),
            val_normal_flagged_count=flagged_mad,
            val_normal_total=n_total,
        )
    )

    return candidates


def select_threshold(
    val_normal_errors: np.ndarray,
    strategy: str = "p99",
) -> ThresholdArtifact:
    """Select an anomaly threshold solely from normal validation reconstruction errors.

    Parameters
    ----------
    val_normal_errors:
        1D array of reconstruction errors computed on normal validation transactions.
    strategy:
        Candidate name such as ``'p95'``, ``'p97.5'``, ``'p99'`` (default), ``'p99.5'``,
        ``'mean+2std'``, ``'mean+3std'``, or ``'median+3mad'``.
    """
    stats = compute_normal_error_stats(val_normal_errors)
    candidates = evaluate_threshold_candidates(val_normal_errors)
    by_name = {c.name: c for c in candidates}

    if strategy not in by_name:
        raise ValueError(
            f"Unknown threshold strategy '{strategy}'. Available: {sorted(by_name.keys())}"
        )

    chosen = by_name[strategy]
    return ThresholdArtifact(
        selected_name=chosen.name,
        selected_method=chosen.method,
        threshold=float(chosen.value),
        val_normal_flag_rate=float(chosen.val_normal_flag_rate),
        val_normal_stats=stats,
        candidates=[asdict(c) for c in candidates],
    )


def flag_anomalies(errors: np.ndarray, threshold: float) -> np.ndarray:
    """Return binary anomaly decisions (1 = flagged, 0 = normal) where error > threshold."""
    arr = np.asarray(errors, dtype=np.float64)
    return (arr > float(threshold)).astype(np.int64)


def save_threshold_artifact(artifact: ThresholdArtifact, output_path: str | Path) -> Path:
    """Persist selected threshold and candidate diagnostics to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(asdict(artifact), fp, indent=2)
    return path


def load_threshold_artifact(artifact_path: str | Path) -> ThresholdArtifact:
    """Load persisted threshold artifact from JSON."""
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Threshold file not found: {path}")
    with path.open("r", encoding="utf-8") as fp:
        data = json.load(fp)
    return ThresholdArtifact(**data)
