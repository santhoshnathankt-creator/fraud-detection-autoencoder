"""Integration tests for dashboard helpers and chart components."""

from __future__ import annotations

import pandas as pd

from app.components import (
    plot_actual_vs_reconstructed,
    plot_anomaly_gauge,
    plot_error_distribution,
    plot_feature_contributions,
    plot_model_comparison,
    plot_outcome_donut,
    plot_training_history,
)
from src.evaluate import EvaluationMetrics


def test_plotly_components_render_without_error() -> None:
    import numpy as np

    results_df = pd.DataFrame(
        {
            "transaction_id": [0, 1, 2],
            "reconstruction_error": [0.1, 0.4, 8.5],
            "decision": ["Normal", "Normal", "Flagged"],
            "actual_label": ["Normal", "Normal", "Fraud"],
        }
    )
    fig_dist = plot_error_distribution(results_df, threshold=1.0, use_log_scale=True)
    assert len(fig_dist.data) >= 1

    fig_gauge = plot_anomaly_gauge(score=8.5, threshold=5.3)
    assert len(fig_gauge.data) == 1

    fig_overlay = plot_actual_vs_reconstructed(
        np.array([0.1, 4.2, -3.1]),
        np.array([0.05, 0.2, -0.1]),
        ["V1", "V14", "V17"],
        top_n=3,
    )
    assert len(fig_overlay.data) == 2

    feat_df = pd.DataFrame(
        {
            "feature": ["V14", "V12", "Amount"],
            "squared_error": [4.0, 2.0, 1.0],
            "contribution_pct": [57.1, 28.6, 14.3],
            "raw_value": [-5.2, -3.1, 120.0],
        }
    )
    fig_feat = plot_feature_contributions(feat_df, tx_id=2)
    assert len(fig_feat.data) == 1

    metrics = EvaluationMetrics(
        model_name="Autoencoder",
        total_transactions=100,
        actual_normal=95,
        actual_fraud=5,
        flagged_count=6,
        flag_rate=0.06,
        tp=4,
        fp=2,
        tn=93,
        fn=1,
        precision=4 / 6,
        recall=4 / 5,
        f1=0.727,
        roc_auc=0.95,
        pr_auc=0.80,
        threshold=1.0,
    )
    fig_donut = plot_outcome_donut(metrics)
    assert len(fig_donut.data) == 1

    fig_hist = plot_training_history({"train_loss": [0.8, 0.4], "val_loss": [0.75, 0.38]})
    assert len(fig_hist.data) == 2

    comp_df = pd.DataFrame(
        {
            "model_name": ["Autoencoder", "Isolation Forest"],
            "precision": [0.4, 0.3],
            "recall": [0.8, 0.7],
            "f1": [0.53, 0.42],
            "pr_auc": [0.65, 0.55],
            "roc_auc": [0.95, 0.94],
        }
    )
    fig_comp = plot_model_comparison(comp_df)
    assert len(fig_comp.data) >= 1


def test_streamlit_app_renders_with_saved_artifacts() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    root_dir = Path(__file__).resolve().parent.parent
    if not (root_dir / "models" / "saved" / "autoencoder.pt").exists():
        return

    at = AppTest.from_file(str(root_dir / "app" / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4
    assert len(at.tabs) == 4

    # Mode B: Click "Analyse Transaction" on a Normal sample, then an Anomalous sample
    analyse_btn = next(b for b in at.button if "Analyse Transaction" in b.label)
    analyse_btn.click().run()
    assert not at.exception

    sample_select = next(s for s in at.selectbox if s.label == "Select Sample Transaction")
    fraud_opt = next(opt for opt in sample_select.options if "Anomalous/Fraud" in opt)
    sample_select.select(fraud_opt).run()
    analyse_btn = next(b for b in at.button if "Analyse Transaction" in b.label)
    analyse_btn.click().run()
    assert not at.exception
    assert len(at.session_state["session_flagged_transactions"]) >= 1

    # Mode A: Switch to Manual Transaction Analysis and verify Amount + Profile runs cleanly with zero errors
    mode_select = next(s for s in at.selectbox if s.label == "Testing Mode")
    mode_select.select("Mode A: Manual Transaction Analysis").run()
    assert not at.exception
    manual_btn = next(b for b in at.button if "Analyse Transaction" in b.label)
    manual_btn.click().run()
    assert not at.exception
    assert len(at.error) == 0

    # Verify dropdown selectors (sensitivity, theme) work cleanly
    sens_select = next(s for s in at.selectbox if s.label == "2. Alert Sensitivity")
    sens_select.select("Catch More Frauds").run()
    assert not at.exception
    theme_select = next(s for s in at.selectbox if s.label == "3. Color Theme")
    theme_select.select("Editorial Warm Stone").run()
    assert not at.exception

    # Verify switching between non-blue palettes works without error
    from app.components import THEME_PALETTES, get_palette

    for name in THEME_PALETTES:
        p = get_palette(name)
        assert p["accent"]
        assert plot_anomaly_gauge(8.5, 5.3, palette=p) is not None

