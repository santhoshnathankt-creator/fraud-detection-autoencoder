"""Curated non-blue fintech themes, CSS animations, and Plotly visualizations."""

from __future__ import annotations

from html import escape
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.evaluate import EvaluationMetrics

CHART_TRANSITION = {"duration": 450, "easing": "cubic-in-out"}

THEME_PALETTES: dict[str, dict[str, str]] = {
    "Amber Terminal": {
        "mode": "dark",
        "bg": "#09090b",
        "bg_glow_1": "rgba(245, 158, 11, 0.14)",
        "bg_glow_2": "rgba(217, 119, 6, 0.08)",
        "surface": "rgba(24, 24, 27, 0.86)",
        "plot_bg": "rgba(24, 24, 27, 0.62)",
        "border": "rgba(255, 255, 255, 0.11)",
        "text": "#fafaf9",
        "muted": "#a1a1aa",
        "accent": "#f59e0b",
        "accent_2": "#fbbf24",
        "accent_text": "#09090b",
        "hero_bg": "linear-gradient(125deg, #09090b, #271a06, #18181b, #2e1d05)",
        "hero_title_grad": "linear-gradient(90deg, #fafaf9, #fcd34d)",
        "normal": "#10b981",
        "fraud": "#ef4444",
        "warn": "#f59e0b",
        "grid": "rgba(161, 161, 170, 0.14)",
        "plotly_template": "plotly_dark",
        "verdict_flagged_bg": "linear-gradient(135deg, rgba(127, 29, 29, 0.45), rgba(24, 24, 27, 0.9))",
        "verdict_flagged_text": "#fee2e2",
        "verdict_normal_bg": "linear-gradient(135deg, rgba(6, 78, 59, 0.45), rgba(24, 24, 27, 0.9))",
        "verdict_normal_text": "#d1fae5",
    },
    "Emerald Vault": {
        "mode": "dark",
        "bg": "#050b08",
        "bg_glow_1": "rgba(16, 185, 129, 0.14)",
        "bg_glow_2": "rgba(52, 211, 153, 0.08)",
        "surface": "rgba(12, 24, 18, 0.86)",
        "plot_bg": "rgba(12, 24, 18, 0.62)",
        "border": "rgba(167, 243, 208, 0.14)",
        "text": "#ecfdf5",
        "muted": "#9ca3af",
        "accent": "#10b981",
        "accent_2": "#34d399",
        "accent_text": "#052e16",
        "hero_bg": "linear-gradient(125deg, #050b08, #063322, #0b1913, #052e16)",
        "hero_title_grad": "linear-gradient(90deg, #ecfdf5, #6ee7b7)",
        "normal": "#10b981",
        "fraud": "#fb7185",
        "warn": "#fbbf24",
        "grid": "rgba(167, 243, 208, 0.12)",
        "plotly_template": "plotly_dark",
        "verdict_flagged_bg": "linear-gradient(135deg, rgba(136, 19, 55, 0.45), rgba(12, 24, 18, 0.9))",
        "verdict_flagged_text": "#ffe4e6",
        "verdict_normal_bg": "linear-gradient(135deg, rgba(6, 95, 70, 0.45), rgba(12, 24, 18, 0.9))",
        "verdict_normal_text": "#d1fae5",
    },
    "Editorial Warm Stone": {
        "mode": "light",
        "bg": "#f5f2eb",
        "bg_glow_1": "rgba(234, 88, 12, 0.08)",
        "bg_glow_2": "rgba(217, 119, 6, 0.06)",
        "surface": "rgba(255, 255, 255, 0.94)",
        "plot_bg": "#ffffff",
        "border": "#e5e0d5",
        "text": "#1c1917",
        "muted": "#57534e",
        "accent": "#ea580c",
        "accent_2": "#c2410c",
        "accent_text": "#ffffff",
        "hero_bg": "linear-gradient(125deg, #1c1917, #431407, #292524, #7c2d12)",
        "hero_title_grad": "linear-gradient(90deg, #fafaf9, #fdba74)",
        "normal": "#15803d",
        "fraud": "#dc2626",
        "warn": "#d97706",
        "grid": "rgba(120, 113, 108, 0.15)",
        "plotly_template": "plotly_white",
        "verdict_flagged_bg": "#fef2f2",
        "verdict_flagged_text": "#7f1d1d",
        "verdict_normal_bg": "#f0fdf4",
        "verdict_normal_text": "#14532d",
    },
}

DEFAULT_PALETTE = THEME_PALETTES["Amber Terminal"]


def get_palette(theme_name: str | None = None) -> dict[str, str]:
    """Return palette dict for the selected theme name."""
    if theme_name and theme_name in THEME_PALETTES:
        return THEME_PALETTES[theme_name]
    return DEFAULT_PALETTE


def inject_custom_css(palette: dict[str, str] | None = None) -> None:
    """Apply selected non-blue palette and smooth tab/card switching animations."""
    p = palette or DEFAULT_PALETTE
    is_light = p["mode"] == "light"
    card_shadow = (
        "0 4px 14px rgba(28, 25, 23, 0.06)"
        if is_light
        else "0 10px 24px rgba(0, 0, 0, 0.42)"
    )
    btn_bg = "#ffffff" if is_light else "rgba(24, 24, 27, 0.85)"
    btn_hover_bg = "#fff7ed" if is_light else "rgba(69, 39, 10, 0.45)"
    select_bg = "#ffffff" if is_light else "#18181b"
    popover_bg = "#ffffff" if is_light else "#18181b"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {p['text']};
        }}
        .stApp {{
            background: radial-gradient(circle at 12% 8%, {p['bg_glow_1']}, transparent 40%),
                        radial-gradient(circle at 88% 18%, {p['bg_glow_2']}, transparent 38%),
                        {p['bg']};
            color: {p['text']};
        }}
        .block-container {{
            padding-top: 1.2rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }}
        [data-testid="stSidebar"] {{
            display: none;
        }}
        h1, h2, h3, h4, h5, label, .stMarkdown, .stCaption {{
            color: {p['text']};
        }}

        @keyframes gradientShift {{
            0% {{ background-position: 0% 50%; }}
            50% {{ background-position: 100% 50%; }}
            100% {{ background-position: 0% 50%; }}
        }}
        @keyframes pulseGlow {{
            0%, 100% {{ transform: scale(1); opacity: 1; box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }}
            50% {{ transform: scale(1.15); opacity: 0.85; box-shadow: 0 0 0 7px rgba(16, 185, 129, 0); }}
        }}
        @keyframes tabSlideFade {{
            0% {{ opacity: 0; transform: translateY(12px) scale(0.995); }}
            100% {{ opacity: 1; transform: translateY(0) scale(1); }}
        }}
        @keyframes cardCascade {{
            0% {{ opacity: 0; transform: translateY(14px); }}
            100% {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes barFill {{
            from {{ width: 0%; }}
        }}

        /* Animated Pill Navigation Tabs */
        [data-baseweb="tab-list"] {{
            background: {p['surface']};
            border: 1px solid {p['border']};
            border-radius: 14px;
            padding: 0.35rem;
            gap: 0.35rem;
            backdrop-filter: blur(10px);
            margin-bottom: 0.95rem;
        }}
        [data-baseweb="tab"] {{
            border-radius: 10px !important;
            padding: 0.55rem 1rem !important;
            color: {p['muted']} !important;
            font-weight: 600 !important;
            transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1) !important;
        }}
        [data-baseweb="tab"]:hover {{
            background: {p['bg_glow_1']} !important;
            color: {p['text']} !important;
            transform: translateY(-1px);
        }}
        [data-baseweb="tab"][aria-selected="true"] {{
            background: linear-gradient(135deg, {p['accent']}, {p['accent_2']}) !important;
            color: {p['accent_text']} !important;
            box-shadow: 0 4px 14px {p['bg_glow_1']} !important;
        }}
        [data-baseweb="tab-highlight"] {{
            display: none !important;
        }}
        div[role="tabpanel"]:not([hidden]) {{
            animation: tabSlideFade 0.42s cubic-bezier(0.16, 1, 0.3, 1);
        }}

        /* Hero Banner */
        .hero-banner {{
            background: {p['hero_bg']};
            background-size: 250% 250%;
            animation: gradientShift 12s ease infinite;
            border: 1px solid {p['border']};
            color: #fafaf9;
            padding: 1.35rem 1.7rem;
            border-radius: 16px;
            margin-bottom: 1rem;
            box-shadow: {card_shadow};
        }}
        .hero-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.6rem;
            margin-bottom: 0.4rem;
        }}
        .hero-title {{
            font-size: 1.62rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            background: {p['hero_title_grad']};
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .live-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: rgba(0, 0, 0, 0.38);
            border: 1px solid rgba(16, 185, 129, 0.45);
            color: #d1fae5;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .pulse-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #10b981;
            animation: pulseGlow 2s infinite;
        }}
        .hero-subtitle {{
            font-size: 0.93rem;
            color: #e7e5e4;
            margin: 0;
            line-height: 1.45;
        }}

        /* KPI Cards */
        .kpi-card {{
            background: {p['surface']};
            border: 1px solid {p['border']};
            border-top: 3px solid var(--accent, {p['accent']});
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: {card_shadow};
            transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
            animation: cardCascade 0.45s ease backwards;
        }}
        .kpi-card:hover {{
            transform: translateY(-4px);
            border-color: {p['accent']};
        }}
        .kpi-label {{
            color: {p['muted']};
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        .kpi-value {{
            color: {p['text']};
            font-size: 1.7rem;
            font-weight: 800;
            margin: 0.18rem 0;
        }}
        .kpi-sub {{
            color: {p['muted']};
            font-size: 0.82rem;
        }}

        /* Verdict Cards */
        .verdict-flagged, .verdict-normal {{
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin: 0.4rem 0 0.8rem 0;
            animation: tabSlideFade 0.38s ease;
        }}
        .verdict-flagged {{
            background: {p['verdict_flagged_bg']};
            border: 1px solid rgba(239, 68, 68, 0.45);
            border-left: 6px solid {p['fraud']};
            color: {p['verdict_flagged_text']};
        }}
        .verdict-normal {{
            background: {p['verdict_normal_bg']};
            border: 1px solid rgba(16, 185, 129, 0.45);
            border-left: 6px solid {p['normal']};
            color: {p['verdict_normal_text']};
        }}
        .risk-meter-track {{
            width: 100%;
            height: 8px;
            background: rgba(161, 161, 170, 0.22);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.65rem;
        }}
        .risk-meter-fill {{
            height: 100%;
            border-radius: 999px;
            transition: width 0.55s cubic-bezier(0.16, 1, 0.3, 1);
            animation: barFill 0.55s ease;
        }}

        .stButton > button {{
            border-radius: 11px !important;
            border: 1px solid {p['border']} !important;
            background: {btn_bg} !important;
            color: {p['text']} !important;
            font-weight: 600 !important;
            padding: 0.6rem 1rem !important;
            transition: all 0.22s ease !important;
        }}
        .stButton > button:hover {{
            border-color: {p['accent']} !important;
            background: {btn_hover_bg} !important;
            transform: translateY(-2px);
        }}

        /* High-contrast Dropdown (Selectbox) styling across all themes */
        [data-baseweb="select"] > div {{
            background-color: {select_bg} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 10px !important;
            color: {p['text']} !important;
            transition: border-color 0.2s ease !important;
        }}
        [data-baseweb="select"] > div:hover {{
            border-color: {p['accent']} !important;
        }}
        [data-baseweb="select"] span,
        [data-baseweb="select"] input,
        [data-baseweb="select"] svg {{
            color: {p['text']} !important;
            fill: {p['text']} !important;
        }}
        [data-baseweb="popover"],
        [data-baseweb="menu"],
        ul[role="listbox"] {{
            background-color: {popover_bg} !important;
            border: 1px solid {p['border']} !important;
            color: {p['text']} !important;
        }}
        li[role="option"] {{
            background-color: {popover_bg} !important;
            color: {p['text']} !important;
        }}
        li[role="option"]:hover {{
            background-color: {p['bg_glow_1']} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header() -> None:
    """Render animated non-blue header."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-top">
                <div class="hero-title">🛡️ Fraud Detection Autoencoder</div>
                <div class="live-pill">
                    <span class="pulse-dot"></span>
                    PyTorch Model Active · Normal-Only Trained
                </div>
            </div>
            <div class="hero-subtitle">
                Select a real transaction or provide a complete record, click <strong>Analyse Transaction</strong>, and inspect the Autoencoder's reconstruction error and feature drivers.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_verdict_card(
    title: str,
    detail_html: str,
    score: float,
    threshold: float,
    is_flagged: bool,
    palette: dict[str, str] | None = None,
) -> None:
    """Render animated status verdict card with smooth risk-meter fill bar."""
    p = palette or DEFAULT_PALETTE
    ratio = score / max(threshold, 1e-6)
    fill_pct = min(max(ratio * 40.0, 6.0), 100.0)
    bar_gradient = (
        f"linear-gradient(90deg, {p['warn']}, {p['fraud']})"
        if is_flagged
        else f"linear-gradient(90deg, {p['normal']}, {p['accent']})"
    )
    css_cls = "verdict-flagged" if is_flagged else "verdict-normal"
    st.markdown(
        f"""
        <div class="{css_cls}">
            <div style="font-size:1.03rem;font-weight:700;margin-bottom:0.2rem;">{title}</div>
            <div style="font-size:0.9rem;opacity:0.95;">{detail_html}</div>
            <div class="risk-meter-track">
                <div class="risk-meter-fill" style="width:{fill_pct:.1f}%;background:{bar_gradient};"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(
    total_tx: int,
    flagged_count: int,
    threshold: float,
    mean_error: float,
    palette: dict[str, str] | None = None,
) -> None:
    """Render 4 staggered KPI cards."""
    p = palette or DEFAULT_PALETTE
    flag_rate = (flagged_count / total_tx * 100.0) if total_tx > 0 else 0.0
    cleared = total_tx - flagged_count
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Transactions Scanned", f"{total_tx:,}", "Loaded into detector", p["accent"], "0.02s"),
        (c2, "Flagged Alerts", f"{flagged_count:,}", f"{flag_rate:.2f}% sent to review", p["fraud"], "0.08s"),
        (c3, "Auto-Cleared", f"{cleared:,}", "Matched normal pattern", p["normal"], "0.14s"),
        (c4, "Alert Threshold", f"{threshold:.2f}", f"Batch avg score: {mean_error:.2f}", p["warn"], "0.20s"),
    ]
    for col, label, value, sub, accent, delay in cards:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" style="--accent:{accent};animation-delay:{delay};">
                    <div class="kpi-label">{escape(label)}</div>
                    <div class="kpi-value">{escape(value)}</div>
                    <div class="kpi-sub">{escape(sub)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_evaluation_cards(metrics: EvaluationMetrics) -> None:
    """Render concise labeled outcome metrics."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fraud Caught", f"{metrics.tp} / {metrics.actual_fraud}", f"{metrics.recall:.1%} recall")
    c2.metric("False Alarms", f"{metrics.fp:,}", f"{metrics.precision:.1%} precision")
    c3.metric("Missed Fraud", f"{metrics.fn}", "Below current threshold")
    c4.metric(
        "Ranking Accuracy",
        f"{metrics.roc_auc:.3f}" if metrics.roc_auc is not None else "N/A",
        "ROC-AUC (1.0 = perfect)",
    )


def plot_anomaly_gauge(
    score: float,
    threshold: float,
    palette: dict[str, str] | None = None,
) -> go.Figure:
    """Visual speedometer gauge styled to active palette."""
    p = palette or DEFAULT_PALETTE
    max_axis = max(threshold * 3.0, score * 1.15, 10.0)
    is_flagged = score > threshold
    bar_color = p["fraud"] if is_flagged else p["normal"]
    normal_step = "rgba(16, 185, 129, 0.16)" if p["mode"] == "dark" else "rgba(21, 128, 61, 0.14)"
    fraud_step = "rgba(239, 68, 68, 0.20)" if p["mode"] == "dark" else "rgba(220, 38, 38, 0.15)"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=float(score),
            number={"font": {"color": p["text"], "size": 34}},
            delta={
                "reference": float(threshold),
                "increasing": {"color": p["fraud"]},
                "decreasing": {"color": p["normal"]},
            },
            title={"text": "Live Anomaly Score vs. Threshold", "font": {"size": 15, "color": p["text"]}},
            gauge={
                "axis": {"range": [0, max_axis], "tickcolor": p["muted"]},
                "bar": {"color": bar_color},
                "bgcolor": p["plot_bg"],
                "steps": [
                    {"range": [0, threshold], "color": normal_step},
                    {"range": [threshold, max_axis], "color": fraud_step},
                ],
                "threshold": {
                    "line": {"color": p["accent"], "width": 4},
                    "thickness": 0.85,
                    "value": float(threshold),
                },
            },
        )
    )
    fig.update_layout(
        template=p["plotly_template"],
        height=280,
        paper_bgcolor=p["plot_bg"],
        margin={"l": 25, "r": 25, "t": 50, "b": 15},
        transition=CHART_TRANSITION,
    )
    return fig


def plot_actual_vs_reconstructed(
    x_scaled: np.ndarray,
    x_recon: np.ndarray,
    feature_names: list[str],
    top_n: int = 10,
    palette: dict[str, str] | None = None,
) -> go.Figure:
    """Side-by-side Actual vs. Autoencoder-Reconstructed values in active palette."""
    p = palette or DEFAULT_PALETTE
    sq_err = (x_scaled - x_recon) ** 2
    top_idx = np.argsort(sq_err)[::-1][:top_n]
    feats = [feature_names[i] for i in top_idx]
    actual_vals = [float(x_scaled[i]) for i in top_idx]
    recon_vals = [float(x_recon[i]) for i in top_idx]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=feats,
            y=actual_vals,
            name="Actual Transaction",
            marker_color=p["fraud"],
            opacity=0.9,
        )
    )
    fig.add_trace(
        go.Bar(
            x=feats,
            y=recon_vals,
            name="Autoencoder Expected (Normal)",
            marker_color=p["accent"],
            opacity=0.9,
        )
    )
    fig.update_layout(
        template=p["plotly_template"],
        title="How the Autoencoder Sees This Transaction (Actual vs. Expected)",
        xaxis_title="Most Unusual Features",
        yaxis_title="Scaled Value",
        barmode="group",
        height=330,
        paper_bgcolor=p["plot_bg"],
        plot_bgcolor=p["plot_bg"],
        yaxis={"gridcolor": p["grid"]},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        margin={"l": 20, "r": 20, "t": 65, "b": 20},
        transition=CHART_TRANSITION,
    )
    return fig


def plot_outcome_donut(
    metrics: EvaluationMetrics,
    palette: dict[str, str] | None = None,
) -> go.Figure:
    """Donut chart showing batch triage outcomes."""
    p = palette or DEFAULT_PALETTE
    labels = ["Auto-Cleared", "Fraud Caught", "False Alarms", "Missed Fraud"]
    values = [metrics.tn, metrics.tp, metrics.fp, metrics.fn]
    colors = [p["normal"], p["accent"], p["warn"], p["fraud"]]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker={"colors": colors, "line": {"color": p["bg"], "width": 2}},
                textinfo="label+value",
            )
        ]
    )
    fig.update_layout(
        template=p["plotly_template"],
        title="Batch Decision Breakdown",
        height=340,
        showlegend=False,
        paper_bgcolor=p["plot_bg"],
        margin={"l": 15, "r": 15, "t": 45, "b": 15},
        transition=CHART_TRANSITION,
    )
    return fig


def plot_error_distribution(
    results_df: pd.DataFrame,
    threshold: float,
    use_log_scale: bool = True,
    palette: dict[str, str] | None = None,
) -> go.Figure:
    """Reconstruction error distribution with threshold cutoff."""
    p = palette or DEFAULT_PALETTE
    df_plot = results_df.copy()
    if use_log_scale:
        df_plot["plot_error"] = np.log10(np.clip(df_plot["reconstruction_error"], 1e-8, None))
        thr_val = float(np.log10(max(threshold, 1e-8)))
        x_label = "log10(Anomaly Score)"
    else:
        cap = float(np.percentile(df_plot["reconstruction_error"], 99.5))
        df_plot["plot_error"] = np.clip(df_plot["reconstruction_error"], 0, max(cap, threshold * 1.5))
        thr_val = float(threshold)
        x_label = "Anomaly Score (clipped at 99.5th pct)"

    color_col = "actual_label" if "actual_label" in df_plot.columns else "decision"
    color_map = {"Normal": p["normal"], "Flagged": p["fraud"], "Fraud": p["fraud"]}

    fig = px.histogram(
        df_plot,
        x="plot_error",
        color=color_col,
        nbins=60,
        barmode="overlay",
        opacity=0.72,
        color_discrete_map=color_map,
        labels={"plot_error": x_label, color_col: "Type"},
        title="Score Separation: Normal vs. Fraudulent Transactions",
        template=p["plotly_template"],
    )
    fig.add_vline(
        x=thr_val,
        line_width=2.5,
        line_dash="dash",
        line_color=p["accent"],
        annotation_text=f"Threshold = {threshold:.2f}",
        annotation_position="top right",
    )
    fig.update_layout(
        height=340,
        paper_bgcolor=p["plot_bg"],
        plot_bgcolor=p["plot_bg"],
        yaxis={"gridcolor": p["grid"]},
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        transition=CHART_TRANSITION,
    )
    return fig


def plot_threshold_tradeoff_curve(
    tradeoff_rows: list[dict[str, Any]],
    active_threshold: float,
    palette: dict[str, str] | None = None,
) -> go.Figure:
    """Recall vs. Precision sensitivity curve."""
    p = palette or DEFAULT_PALETTE
    df = pd.DataFrame(tradeoff_rows).reset_index(drop=True)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["candidate"],
            y=df["recall"] * 100.0,
            mode="lines+markers+text",
            name="Fraud Caught (%)",
            text=df["recall"].map(lambda v: f"{v:.0%}"),
            textposition="top center",
            line={"color": p["accent"], "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["candidate"],
            y=df["precision"] * 100.0,
            mode="lines+markers+text",
            name="Alert Precision (%)",
            text=df["precision"].map(lambda v: f"{v:.0%}"),
            textposition="bottom center",
            line={"color": p["normal"], "width": 3},
        )
    )
    if not df.empty:
        closest_idx = int((df["threshold"] - active_threshold).abs().idxmin())
        fig.add_vline(
            x=closest_idx,
            line_dash="dot",
            line_color=p["fraud"],
            annotation_text="Active",
            annotation_position="top left",
        )
    fig.update_layout(
        template=p["plotly_template"],
        title="Sensitivity Trade-Off: Catch Rate vs. Precision",
        xaxis_title="Preset",
        yaxis_title="Percentage (%)",
        yaxis_range=[0, 110],
        yaxis={"gridcolor": p["grid"]},
        height=340,
        paper_bgcolor=p["plot_bg"],
        plot_bgcolor=p["plot_bg"],
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        transition=CHART_TRANSITION,
    )
    return fig


def plot_feature_contributions(
    feature_df: pd.DataFrame,
    tx_id: int | str,
    palette: dict[str, str] | None = None,
) -> go.Figure:
    """Horizontal bar chart of top error drivers."""
    p = palette or DEFAULT_PALETTE
    ordered = feature_df.sort_values("squared_error", ascending=True)
    fig = px.bar(
        ordered,
        x="squared_error",
        y="feature",
        orientation="h",
        text=ordered["contribution_pct"].map(lambda v: f"{v:.1f}%"),
        color="contribution_pct",
        color_continuous_scale=["#fbbf24", "#f97316", "#dc2626"],
        labels={"squared_error": "Error Contribution", "feature": "Feature"},
        title=f"Why Transaction #{tx_id} Scored High",
        template=p["plotly_template"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        height=330,
        coloraxis_showscale=False,
        paper_bgcolor=p["plot_bg"],
        plot_bgcolor=p["plot_bg"],
        xaxis={"gridcolor": p["grid"]},
        margin={"l": 20, "r": 50, "t": 45, "b": 20},
        transition=CHART_TRANSITION,
    )
    return fig


def plot_training_history(
    history: dict[str, list[float]],
    palette: dict[str, str] | None = None,
) -> go.Figure:
    """Autoencoder learning curve."""
    p = palette or DEFAULT_PALETTE
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history.get("train_loss", []),
            mode="lines+markers",
            name="Train Error (Normal Only)",
            line={"color": p["accent"], "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history.get("val_loss", []),
            mode="lines+markers",
            name="Validation Error (Normal Only)",
            line={"color": p["normal"], "width": 2.5},
        )
    )
    fig.update_layout(
        template=p["plotly_template"],
        title="How the Model Learned Normal Patterns Over 35 Epochs",
        xaxis_title="Epoch",
        yaxis_title="Reconstruction Error",
        yaxis={"gridcolor": p["grid"]},
        height=320,
        paper_bgcolor=p["plot_bg"],
        plot_bgcolor=p["plot_bg"],
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        transition=CHART_TRANSITION,
    )
    return fig


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    palette: dict[str, str] | None = None,
) -> go.Figure:
    """Model comparison bar chart in non-blue palette."""
    p = palette or DEFAULT_PALETTE
    metric_cols = [c for c in ["recall", "precision", "pr_auc", "roc_auc"] if c in comparison_df.columns]
    melted = comparison_df.melt(
        id_vars=["model_name"],
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )
    label_map = {
        "recall": "Fraud Catch Rate (Recall)",
        "precision": "Alert Precision",
        "pr_auc": "PR-AUC",
        "roc_auc": "ROC-AUC",
    }
    melted["Metric"] = melted["Metric"].map(lambda m: label_map.get(m, m))
    fig = px.bar(
        melted,
        x="model_name",
        y="Score",
        color="Metric",
        barmode="group",
        text_auto=".2f",
        title="Model Showdown on 56,962 Unseen Transactions",
        labels={"model_name": "Detector"},
        template=p["plotly_template"],
        color_discrete_sequence=[p["accent"], p["normal"], p["warn"], p["fraud"]],
    )
    fig.update_layout(
        yaxis_range=[0, 1.08],
        yaxis={"gridcolor": p["grid"]},
        height=370,
        paper_bgcolor=p["plot_bg"],
        plot_bgcolor=p["plot_bg"],
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        transition=CHART_TRANSITION,
    )
    return fig
