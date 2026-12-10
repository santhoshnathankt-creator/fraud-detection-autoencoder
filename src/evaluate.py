"""Held-out evaluation metrics and threshold sensitivity reporting.

Labels are used strictly here for post-hoc evaluation and must never be fed back
into preprocessing, model training, or threshold selection.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class EvaluationMetrics:
    """Evaluation metrics computed on a held-out labelled dataset."""

    model_name: str
    total_transactions: int
    actual_normal: int
    actual_fraud: int
    flagged_count: int
    flag_rate: float
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    pr_auc: float | None
    threshold: float | None = None


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None = None,
    model_name: str = "Autoencoder",
    threshold: float | None = None,
) -> EvaluationMetrics:
    """Compute classification and anomaly-ranking metrics on held-out test labels."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)

    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if yt.size == 0:
        raise ValueError("Cannot evaluate on an empty dataset.")

    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    precision = float(precision_score(yt, yp, zero_division=0))
    recall = float(recall_score(yt, yp, zero_division=0))
    f1 = float(f1_score(yt, yp, zero_division=0))

    roc_auc: float | None = None
    pr_auc: float | None = None
    if scores is not None and len(np.unique(yt)) == 2:
        sc = np.asarray(scores, dtype=np.float64)
        roc_auc = float(roc_auc_score(yt, sc))
        pr_auc = float(average_precision_score(yt, sc))

    total = int(yt.size)
    flagged = int(np.sum(yp == 1))
    return EvaluationMetrics(
        model_name=model_name,
        total_transactions=total,
        actual_normal=int(np.sum(yt == 0)),
        actual_fraud=int(np.sum(yt == 1)),
        flagged_count=flagged,
        flag_rate=float(flagged / total),
        tp=int(tp),
        fp=int(fp),
        tn=int(tn),
        fn=int(fn),
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        threshold=threshold,
    )


def evaluate_threshold_tradeoffs(
    y_true: np.ndarray,
    scores: np.ndarray,
    candidates: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate precision/recall/F1 trade-offs for pre-selected normal validation thresholds.

    Note: Candidate thresholds must already be determined from normal validation errors
    before calling this reporting function.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for cand in candidates:
        thr = float(cand["value"])
        preds = (sc > thr).astype(np.int64)
        metrics = evaluate_predictions(
            yt, preds, scores=sc, model_name=cand["name"], threshold=thr
        )
        rows.append(
            {
                "candidate": cand["name"],
                "method": cand["method"],
                "threshold": thr,
                "val_normal_flag_rate": cand.get("val_normal_flag_rate"),
                "test_flag_rate": metrics.flag_rate,
                "flagged_count": metrics.flagged_count,
                "tp": metrics.tp,
                "fp": metrics.fp,
                "fn": metrics.fn,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
            }
        )
    return rows


def save_evaluation_json(payload: dict[str, Any], output_path: str | Path) -> Path:
    """Save evaluation results dictionary to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    return path


def metrics_to_dict(metrics: EvaluationMetrics) -> dict[str, Any]:
    """Convert EvaluationMetrics dataclass to plain dict."""
    return asdict(metrics)
