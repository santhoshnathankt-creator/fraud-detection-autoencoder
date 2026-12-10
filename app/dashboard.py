"""Interactive visual dashboard with zero-sidebar controls and live function demos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch

from app.components import (
    THEME_PALETTES,
    get_palette,
    inject_custom_css,
    plot_actual_vs_reconstructed,
    plot_anomaly_gauge,
    plot_error_distribution,
    plot_feature_contributions,
    plot_model_comparison,
    plot_outcome_donut,
    plot_threshold_tradeoff_curve,
    plot_training_history,
    render_evaluation_cards,
    render_hero_header,
    render_kpi_cards,
    render_verdict_card,
)
from src.data_preprocessing import (
    DataValidationError,
    LABEL_COLUMN,
    load_and_validate_csv,
    summarize_dataset,
)
from src.evaluate import evaluate_predictions, evaluate_threshold_tradeoffs
from src.predict import (
    DEFAULT_MODEL_DIR,
    FraudDetector,
    SingleTransactionResult,
)

SAMPLE_TEST_PATH = Path("data/processed/sample_test.csv")
REPORTS_DIR = Path("reports")

SENSITIVITY_MODES: dict[str, tuple[str, str]] = {
    "Catch More Frauds": ("p95", "Sensitive (catches ~90% of fraud, more alerts to review)"),
    "Balanced (Recommended)": ("p99", "Balanced (~1% normal alert rate, strong catch rate)"),
    "Fewer False Alarms": ("mean+3std", "Strict (minimizes false alarms, flags top anomalies)"),
    "Custom": ("custom", "Set your own exact threshold number"),
}


@st.cache_resource
def load_cached_detector(model_dir: str = str(DEFAULT_MODEL_DIR)) -> FraudDetector:
    """Load and cache trained Autoencoder, preprocessor, and threshold artifact."""
    return FraudDetector.from_artifacts(model_dir=model_dir, device="cpu")


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _classify_risk_tier(ratio: float) -> str:
    if ratio >= 5.0:
        return "Critical (>=5x)"
    if ratio >= 2.0:
        return "High (2x-5x)"
    if ratio > 1.0:
        return "Elevated (1x-2x)"
    return "Normal"


def _compute_scaled_and_reconstructed(
    detector: FraudDetector,
    row_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return scaled input vector and autoencoder reconstruction for visual comparison."""
    x_scaled = detector.preprocessor.transform(row_df[detector.feature_names]).astype(np.float32)
    with torch.no_grad():
        tensor_in = torch.from_numpy(x_scaled)
        recon = detector.model(tensor_in).cpu().numpy()
    return x_scaled[0], recon[0]


def _render_visual_tx_deep_dive(
    detector: FraudDetector,
    bundle: Any,
    tx_id: int,
    threshold: float,
    palette: dict[str, str],
) -> None:
    """Render visual gauge + Actual-vs-Expected bars + top driver bars for one transaction."""
    row_info = bundle.results_df.loc[bundle.results_df["transaction_id"] == tx_id].iloc[0]
    score = float(row_info["reconstruction_error"])
    ratio = float(row_info["error_to_threshold_ratio"])
    is_flagged = int(row_info["is_flagged"]) == 1

    truth_tag = (
        f" · Actual Label: <strong>{row_info['actual_label']}</strong>"
        if "actual_label" in row_info
        else ""
    )
    if is_flagged:
        render_verdict_card(
            title=f"🚨 FLAGGED FOR REVIEW — Transaction #{tx_id}",
            detail_html=(
                f"Score <strong>{score:.2f}</strong> is <strong>{ratio:.1f}x</strong> "
                f"above threshold ({threshold:.2f}){truth_tag}."
            ),
            score=score,
            threshold=threshold,
            is_flagged=True,
            palette=palette,
        )
    else:
        render_verdict_card(
            title=f"✅ AUTO-CLEARED — Transaction #{tx_id}",
            detail_html=(
                f"Score <strong>{score:.2f}</strong> is safely below threshold ({threshold:.2f}){truth_tag}."
            ),
            score=score,
            threshold=threshold,
            is_flagged=False,
            palette=palette,
        )

    single_row_df = bundle.X_raw.iloc[[int(tx_id)]]
    x_scaled, x_recon = _compute_scaled_and_reconstructed(detector, single_row_df)
    feat_df = detector.explain_transaction(bundle, row_index=int(tx_id), top_k=8)

    col_gauge, col_overlay = st.columns([0.9, 1.4])
    with col_gauge:
        st.plotly_chart(
            plot_anomaly_gauge(score, threshold, palette=palette),
            width="stretch",
            key=f"triage_gauge_{tx_id}",
        )
    with col_overlay:
        st.plotly_chart(
            plot_actual_vs_reconstructed(
                x_scaled, x_recon, detector.feature_names, top_n=10, palette=palette
            ),
            width="stretch",
            key=f"triage_overlay_{tx_id}",
        )

    st.plotly_chart(
        plot_feature_contributions(feat_df, tx_id=int(tx_id), palette=palette),
        width="stretch",
        key=f"triage_contrib_{tx_id}",
    )


def _build_sample_options(
    df: pd.DataFrame,
    results_df: pd.DataFrame,
    max_per_class: int = 12,
) -> list[tuple[str, int]]:
    """Build curated dropdown options of normal and anomalous held-out transactions."""
    options: list[tuple[str, int]] = []
    if LABEL_COLUMN in df.columns:
        normal_df = df[df[LABEL_COLUMN] == 0]
        fraud_df = df[df[LABEL_COLUMN] == 1]

        if not normal_df.empty:
            sorted_norm = normal_df.sort_values("Amount") if "Amount" in normal_df.columns else normal_df
            step = max(1, len(sorted_norm) // max_per_class)
            picked_norm = sorted_norm.iloc[::step].head(max_per_class)
            for idx, row in picked_norm.iterrows():
                amt = float(row["Amount"]) if "Amount" in row else 0.0
                options.append((f"Sample #{int(idx)} — Amount: ${amt:,.2f} (Normal Example)", int(idx)))

        if not fraud_df.empty:
            # Order anomalous examples by reconstruction error descending so flagged anomalies appear first
            fraud_scores = results_df.loc[fraud_df.index, "reconstruction_error"].sort_values(ascending=False)
            picked_fraud = fraud_df.loc[fraud_scores.head(max_per_class).index]
            for idx, row in picked_fraud.iterrows():
                amt = float(row["Amount"]) if "Amount" in row else 0.0
                options.append((f"Sample #{int(idx)} — Amount: ${amt:,.2f} (Anomalous/Fraud Example)", int(idx)))
    else:
        for idx, row in df.head(max_per_class * 2).iterrows():
            amt = float(row["Amount"]) if "Amount" in row else 0.0
            options.append((f"Sample #{int(idx)} — Amount: ${amt:,.2f}", int(idx)))

    return options


def _record_session_flagged(
    result: SingleTransactionResult,
    source_desc: str,
) -> None:
    """Append an anomalous analysis result to the session flagged transaction list."""
    if not result.is_flagged:
        return
    if "session_flagged_transactions" not in st.session_state:
        st.session_state["session_flagged_transactions"] = []

    top_drivers = ", ".join(
        f"{r['feature']} ({r['contribution_pct']:.1f}%)"
        for _, r in result.feature_contributions.head(3).iterrows()
    )
    entry = {
        "source": source_desc,
        "Amount": round(float(result.amount or 0.0), 2),
        "reconstruction_error": round(result.reconstruction_error, 4),
        "threshold": round(result.threshold, 4),
        "difference_above_threshold": round(result.difference_above_threshold, 4),
        "status": "ANOMALY DETECTED",
        "actual_label": result.actual_label or "Unlabeled",
        "top_contributing_features": top_drivers,
    }
    history: list[dict[str, Any]] = st.session_state["session_flagged_transactions"]
    if not history or history[0] != entry:
        history.insert(0, entry)


def _render_analysis_result(
    result: SingleTransactionResult,
    source_desc: str,
    palette: dict[str, str],
) -> None:
    """Render full Autoencoder single-transaction result, evaluation, and preserved visuals."""
    amt_str = f"${result.amount:,.2f}" if result.amount is not None else "N/A"
    if result.is_flagged:
        render_verdict_card(
            title=f"⚠️ ANOMALY DETECTED — {result.status_label}",
            detail_html=(
                f"<strong>Source:</strong> {source_desc} &nbsp;|&nbsp; "
                f"<strong>Amount:</strong> {amt_str}<br/>"
                f"<strong>Reconstruction Error:</strong> <strong>{result.reconstruction_error:.4f}</strong> &nbsp;|&nbsp; "
                f"<strong>Configured Threshold:</strong> <strong>{result.threshold:.4f}</strong> &nbsp;|&nbsp; "
                f"<strong>Difference Above Threshold:</strong> <strong>+{result.difference_above_threshold:.4f}</strong> "
                f"(<strong>{result.error_to_threshold_ratio:.2f}x</strong>)<br/>"
                "This transaction differs significantly from the learned normal patterns and has been added to the "
                "<strong>Flagged Transaction List</strong> for analyst review. "
                "<em>Note: An anomaly detection is not automatically confirmed fraud.</em>"
            ),
            score=result.reconstruction_error,
            threshold=result.threshold,
            is_flagged=True,
            palette=palette,
        )
    else:
        render_verdict_card(
            title=f"✅ NORMAL — {result.status_label}",
            detail_html=(
                f"<strong>Source:</strong> {source_desc} &nbsp;|&nbsp; "
                f"<strong>Amount:</strong> {amt_str}<br/>"
                f"<strong>Reconstruction Error:</strong> <strong>{result.reconstruction_error:.4f}</strong> &nbsp;|&nbsp; "
                f"<strong>Configured Threshold:</strong> <strong>{result.threshold:.4f}</strong><br/>"
                "This transaction falls within the learned normal transaction pattern. "
                "<em>Note: An anomaly score flags unusual patterns for review and does not automatically confirm or rule out all fraud.</em>"
            ),
            score=result.reconstruction_error,
            threshold=result.threshold,
            is_flagged=False,
            palette=palette,
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Transaction Amount", amt_str)
    m2.metric("Reconstruction Error", f"{result.reconstruction_error:.4f}")
    m3.metric("Threshold (T)", f"{result.threshold:.4f}")
    m4.metric(
        "Error - Threshold",
        f"{result.difference_above_threshold:+.4f}",
        "Flagged (> 0)" if result.is_flagged else "Within normal range",
    )

    if result.actual_class is not None:
        matched = (result.actual_class == 1 and result.is_flagged) or (
            result.actual_class == 0 and not result.is_flagged
        )
        outcome_note = "Matches held-out dataset label" if matched else "Differs from held-out dataset label"
        st.info(
            f"**Held-Out Ground Truth Evaluation (Class was excluded from Autoencoder input):** "
            f"Actual Dataset Label = **{result.actual_label} (`Class = {result.actual_class}`)** · {outcome_note}."
        )

    g_col, o_col = st.columns([0.9, 1.4])
    with g_col:
        st.plotly_chart(
            plot_anomaly_gauge(result.reconstruction_error, result.threshold, palette=palette),
            width="stretch",
            key="analysis_gauge",
        )
    with o_col:
        st.plotly_chart(
            plot_actual_vs_reconstructed(
                result.x_scaled,
                result.x_reconstructed,
                result.feature_names,
                top_n=10,
                palette=palette,
            ),
            width="stretch",
            key="analysis_overlay",
        )

    st.plotly_chart(
        plot_feature_contributions(
            result.feature_contributions, tx_id=source_desc, palette=palette
        ),
        width="stretch",
        key="analysis_contrib",
    )
    st.dataframe(result.feature_contributions, width="stretch", hide_index=True)


def render_dashboard() -> None:
    """Main Streamlit dashboard orchestration (clean canvas controls, no sidebar clutter)."""
    theme_options = list(THEME_PALETTES.keys())
    if "active_theme" not in st.session_state:
        st.session_state["active_theme"] = theme_options[0]

    palette = get_palette(st.session_state["active_theme"])
    inject_custom_css(palette)
    render_hero_header()

    try:
        detector = load_cached_detector()
    except FileNotFoundError as exc:
        st.error(
            f"Trained model artifacts not found ({exc}). Run `python -m src.train` first."
        )
        return

    # ------------------------------------------------------------------
    # TOP INTERACTIVE DROPDOWN BAR (CLEAN SLIDEDOWNS — NO CLIPPED PILLS)
    # ------------------------------------------------------------------
    ctrl_left, ctrl_mid, ctrl_right = st.columns([1.1, 1.35, 0.95])

    with ctrl_left:
        data_source = st.selectbox(
            "1. Choose Data",
            options=["Built-in Test Data (2,498 tx)", "Upload CSV"],
            index=0,
        )

    with ctrl_mid:
        sens_choice = st.selectbox(
            "2. Alert Sensitivity",
            options=list(SENSITIVITY_MODES.keys()),
            index=1,
        )

    with ctrl_right:
        chosen_theme = st.selectbox(
            "3. Color Theme",
            options=theme_options,
            index=theme_options.index(st.session_state["active_theme"]),
        )
        if chosen_theme != st.session_state["active_theme"]:
            st.session_state["active_theme"] = chosen_theme
            st.rerun()

    cand_by_name = {c["name"]: float(c["value"]) for c in detector.threshold_artifact.candidates}
    strat_key, strat_hint = SENSITIVITY_MODES[sens_choice]

    if strat_key == "custom":
        c_slider, c_hint = st.columns([1.2, 1.8])
        with c_slider:
            active_threshold = float(
                st.slider(
                    "Custom Threshold Cutoff",
                    min_value=0.5,
                    max_value=25.0,
                    value=float(detector.threshold_artifact.threshold),
                    step=0.25,
                )
            )
        with c_hint:
            st.caption(f"Transactions with anomaly score above **{active_threshold:.2f}** are flagged.")
    else:
        active_threshold = cand_by_name.get(strat_key, float(detector.threshold_artifact.threshold))
        st.caption(f"**Active mode:** {sens_choice} — {strat_hint} (Threshold = `{active_threshold:.2f}`)")

    uploaded_file = None
    if data_source == "Upload CSV":
        up_col, tpl_col = st.columns([2.0, 1.0])
        with up_col:
            uploaded_file = st.file_uploader(
                "Drop your transaction CSV here",
                type=["csv"],
                label_visibility="collapsed",
            )
        with tpl_col:
            if SAMPLE_TEST_PATH.exists():
                st.download_button(
                    label="⬇️ Download Sample CSV Template",
                    data=SAMPLE_TEST_PATH.read_bytes(),
                    file_name="sample_transactions.csv",
                    mime="text/csv",
                )

    # Load and validate data
    if data_source == "Built-in Test Data (2,498 tx)":
        if not SAMPLE_TEST_PATH.exists():
            st.warning(f"Missing `{SAMPLE_TEST_PATH}`. Run `python -m src.train` first.")
            return
        try:
            df = load_and_validate_csv(
                SAMPLE_TEST_PATH, expected_features=detector.feature_names, require_label=False
            )
        except DataValidationError as exc:
            st.error(f"Dataset error: {exc}")
            return
    else:
        if uploaded_file is None:
            st.info("Upload a CSV file above (or click **Built-in Test Data** to explore right away).")
            return
        try:
            df = load_and_validate_csv(
                uploaded_file, expected_features=detector.feature_names, require_label=False
            )
        except DataValidationError as exc:
            st.error(f"Invalid CSV file: {exc}")
            return

    summary = summarize_dataset(df)
    if summary["missing_values_total"] > 0:
        st.warning(
            f"Imputed {summary['missing_values_total']} missing numeric value(s) using normal training medians."
        )

    bundle = detector.predict(df, threshold_override=active_threshold, top_k_features=3)
    results_df = bundle.results_df.copy()
    results_df["risk_tier"] = results_df["error_to_threshold_ratio"].map(_classify_risk_tier)

    # ------------------------------------------------------------------
    # 4 INTERACTIVE VISUAL TABS
    # ------------------------------------------------------------------
    tab_analyze, tab_overview, tab_triage, tab_models = st.tabs(
        [
            "🔎 Analyse Transaction",
            "📊 Batch Scan & Outcomes",
            "🚨 Clickable Alert Queue",
            "🏆 Model Showdown",
        ]
    )

    # ==================================================================
    # TAB 1: TRANSACTION INPUT & AUTOENCODER ANALYSIS (MODE A & MODE B)
    # ==================================================================
    with tab_analyze:
        st.subheader("Transaction Analysis Workflow")
        testing_mode = st.selectbox(
            "Testing Mode",
            options=[
                "Mode B: Sample Transaction Testing (Held-Out Dataset)",
                "Mode A: Manual Transaction Analysis",
            ],
            index=0,
        )

        if testing_mode.startswith("Mode B"):
            st.caption(
                "Select a real held-out transaction record below. All required features (V1–V28, Amount) "
                "are loaded automatically in exact training order, and `Class` is stripped before Autoencoder scoring."
            )
            sample_options = _build_sample_options(df, results_df, max_per_class=12)
            option_labels = [lbl for lbl, _ in sample_options]
            label_to_idx = dict(sample_options)

            chosen_sample_label = st.selectbox(
                "Select Sample Transaction",
                options=option_labels,
                index=0,
            )
            sample_row_idx = label_to_idx[chosen_sample_label]
            selected_row = df.iloc[[sample_row_idx]]
            sample_amt = float(selected_row["Amount"].iloc[0]) if "Amount" in selected_row.columns else 0.0
            st.caption(
                f"Selected record **#{sample_row_idx}** · **Amount:** `${sample_amt:,.2f}` · "
                f"**Model Input Features:** `{len(detector.feature_names)}` (`V1`–`V28`, `Amount`; `Class` excluded)"
            )

            if st.button("🔎 Analyse Transaction", type="primary", key="analyse_sample_btn"):
                try:
                    result = detector.analyze_transaction(
                        selected_row,
                        threshold_override=active_threshold,
                        top_k_features=8,
                    )
                    source_tag = f"Sample #{sample_row_idx}"
                    st.session_state["last_tx_analysis"] = (result, source_tag)
                    _record_session_flagged(result, source_tag)
                except DataValidationError as exc:
                    st.error(f"Validation error: {exc}")

        else:
            st.caption(
                "Enter a Transaction Amount ($) and choose how the remaining 28 anonymized features (V1–V28) "
                "are loaded from real held-out records or your own 1-row CSV. Missing features are never randomly generated."
            )
            manual_amount = st.number_input(
                "Transaction Amount ($)",
                min_value=0.0,
                value=130.00,
                step=10.0,
                format="%.2f",
            )
            feature_source_mode = st.selectbox(
                "Transaction Profile / Feature Source (V1–V28)",
                options=[
                    "Typical Normal Profile (Nearest Held-Out Normal Record)",
                    "Suspicious Pattern Profile (Nearest Held-Out Anomalous Record)",
                    "Upload Custom Transaction CSV",
                ],
                index=0,
            )

            if feature_source_mode.startswith("Typical Normal Profile"):
                if LABEL_COLUMN in df.columns:
                    pool_df = df[df[LABEL_COLUMN] == 0]
                else:
                    pool_df = df.loc[results_df[results_df["is_flagged"] == 0].index]
                if pool_df.empty:
                    pool_df = df

                nearest_idx = int((pool_df["Amount"] - float(manual_amount)).abs().idxmin())
                orig_amt = float(df.loc[nearest_idx, "Amount"])
                st.caption(
                    f"Uses complete V1–V28 features from real held-out normal record **#{nearest_idx}** "
                    f"(original amount `${orig_amt:,.2f}`) with your entered Amount (`${manual_amount:,.2f}`)."
                )

                if st.button("🔎 Analyse Transaction", type="primary", key="analyse_manual_normal_btn"):
                    try:
                        record_df = df.loc[[nearest_idx]].drop(columns=[LABEL_COLUMN], errors="ignore").copy()
                        record_df["Amount"] = float(manual_amount)
                        result = detector.analyze_transaction(
                            record_df,
                            threshold_override=active_threshold,
                            top_k_features=8,
                        )
                        source_tag = f"Manual (${manual_amount:,.2f} · Normal Profile #{nearest_idx})"
                        st.session_state["last_tx_analysis"] = (result, source_tag)
                        _record_session_flagged(result, source_tag)
                    except DataValidationError as exc:
                        st.error(f"Validation error: {exc}")

            elif feature_source_mode.startswith("Suspicious Pattern Profile"):
                if LABEL_COLUMN in df.columns:
                    fraud_pool = df[df[LABEL_COLUMN] == 1]
                    if not fraud_pool.empty:
                        flagged_mask = results_df.loc[fraud_pool.index, "is_flagged"] == 1
                        pool_df = fraud_pool.loc[flagged_mask] if flagged_mask.any() else fraud_pool
                    else:
                        pool_df = df
                else:
                    pool_df = df.loc[results_df[results_df["is_flagged"] == 1].index]
                if pool_df.empty:
                    pool_df = df.loc[[int(results_df["reconstruction_error"].idxmax())]]

                nearest_idx = int((pool_df["Amount"] - float(manual_amount)).abs().idxmin())
                orig_amt = float(df.loc[nearest_idx, "Amount"])
                st.caption(
                    f"Uses complete V1–V28 features from real held-out anomalous record **#{nearest_idx}** "
                    f"(original amount `${orig_amt:,.2f}`) with your entered Amount (`${manual_amount:,.2f}`)."
                )

                if st.button("🔎 Analyse Transaction", type="primary", key="analyse_manual_anom_btn"):
                    try:
                        record_df = df.loc[[nearest_idx]].drop(columns=[LABEL_COLUMN], errors="ignore").copy()
                        record_df["Amount"] = float(manual_amount)
                        result = detector.analyze_transaction(
                            record_df,
                            threshold_override=active_threshold,
                            top_k_features=8,
                        )
                        source_tag = f"Manual (${manual_amount:,.2f} · Anomalous Profile #{nearest_idx})"
                        st.session_state["last_tx_analysis"] = (result, source_tag)
                        _record_session_flagged(result, source_tag)
                    except DataValidationError as exc:
                        st.error(f"Validation error: {exc}")

            else:
                up_col, tpl_col = st.columns([1.8, 1.0])
                with up_col:
                    manual_csv = st.file_uploader(
                        "Upload transaction CSV (1 or more rows)",
                        type=["csv"],
                        key="manual_single_csv_uploader",
                    )
                with tpl_col:
                    single_template = df.iloc[[0]].drop(columns=[LABEL_COLUMN], errors="ignore")
                    st.download_button(
                        label="⬇️ Download 1-Row Sample CSV",
                        data=single_template.to_csv(index=False).encode("utf-8"),
                        file_name="single_transaction_sample.csv",
                        mime="text/csv",
                    )

                if manual_csv is None:
                    st.info(
                        "Upload any valid transaction CSV above (1 row or multi-row like `kaggle_demo_mini_20.csv`), "
                        "or switch the dropdown to **Typical Normal Profile** to test immediately with your entered Amount."
                    )
                else:
                    try:
                        manual_csv.seek(0)
                        manual_df = load_and_validate_csv(
                            manual_csv,
                            expected_features=detector.feature_names,
                            require_label=False,
                            allow_missing_values=True,
                        )
                        if manual_df[detector.feature_names].isna().any().any():
                            st.warning(
                                "Detected missing values in uploaded CSV; imputed using training normal medians."
                            )
                            imputed = detector.preprocessor.named_steps["imputer"].transform(
                                manual_df[detector.feature_names]
                            )
                            manual_df[detector.feature_names] = imputed

                        chosen_csv_idx = 0
                        if len(manual_df) > 1:
                            st.success(
                                f"Loaded **{len(manual_df):,}** transactions from CSV. Pick a row below to analyse."
                            )
                            preview_limit = min(len(manual_df), 200)
                            row_options = [
                                (
                                    f"Row #{i} — Amount: ${float(manual_df.loc[i, 'Amount']):,.2f}"
                                    + (
                                        f" ({'Fraud' if int(manual_df.loc[i, LABEL_COLUMN]) == 1 else 'Normal'})"
                                        if LABEL_COLUMN in manual_df.columns
                                        else ""
                                    ),
                                    i,
                                )
                                for i in range(preview_limit)
                            ]
                            row_map = dict(row_options)
                            picked_row_label = st.selectbox(
                                "Select transaction row from uploaded CSV",
                                options=[lbl for lbl, _ in row_options],
                                index=0,
                            )
                            chosen_csv_idx = row_map[picked_row_label]

                        apply_entered_amount = st.checkbox(
                            "Override CSV row Amount with the Transaction Amount ($) entered above",
                            value=False,
                        )

                        if st.button("🔎 Analyse Transaction", type="primary", key="analyse_manual_csv_btn"):
                            row_df = manual_df.iloc[[chosen_csv_idx]].copy()
                            if apply_entered_amount:
                                row_df["Amount"] = float(manual_amount)
                            result = detector.analyze_transaction(
                                row_df,
                                threshold_override=active_threshold,
                                top_k_features=8,
                            )
                            source_tag = f"Uploaded CSV (Row #{chosen_csv_idx})"
                            st.session_state["last_tx_analysis"] = (result, source_tag)
                            _record_session_flagged(result, source_tag)
                    except DataValidationError as exc:
                        st.error(f"Validation error: {exc}")

        if "last_tx_analysis" in st.session_state:
            last_result, last_source = st.session_state["last_tx_analysis"]
            st.markdown("---")
            _render_analysis_result(last_result, source_desc=last_source, palette=palette)
        else:
            st.info("Click **🔎 Analyse Transaction** above to run the trained Autoencoder and view the result.")

    # ==================================================================
    # TAB 2: BATCH SCAN & OUTCOMES
    # ==================================================================
    with tab_overview:
        flagged_count = int(results_df["is_flagged"].sum())
        mean_err = float(results_df["reconstruction_error"].mean())
        render_kpi_cards(
            total_tx=len(results_df),
            flagged_count=flagged_count,
            threshold=active_threshold,
            mean_error=mean_err,
            palette=palette,
        )

        if bundle.y_true is not None:
            metrics = evaluate_predictions(
                bundle.y_true,
                results_df["is_flagged"].to_numpy(),
                scores=results_df["reconstruction_error"].to_numpy(),
                model_name="Autoencoder",
                threshold=active_threshold,
            )
            st.markdown("")
            render_evaluation_cards(metrics)

            c_left, c_right = st.columns([0.95, 1.35])
            with c_left:
                st.plotly_chart(plot_outcome_donut(metrics, palette=palette), width="stretch")
            with c_right:
                st.plotly_chart(
                    plot_error_distribution(
                        results_df, active_threshold, use_log_scale=True, palette=palette
                    ),
                    width="stretch",
                )

            cand_tradeoffs = evaluate_threshold_tradeoffs(
                bundle.y_true,
                results_df["reconstruction_error"].to_numpy(),
                detector.threshold_artifact.candidates,
            )
            for row in cand_tradeoffs:
                row["flag_rate"] = row["test_flag_rate"]
            st.plotly_chart(
                plot_threshold_tradeoff_curve(cand_tradeoffs, active_threshold, palette=palette),
                width="stretch",
            )
        else:
            st.plotly_chart(
                plot_error_distribution(
                    results_df, active_threshold, use_log_scale=True, palette=palette
                ),
                width="stretch",
            )
            st.info("Uploaded CSV has no `Class` label column — showing unsupervised anomaly scores.")

    # ==================================================================
    # TAB 3: CLICKABLE ALERT TRIAGE QUEUE
    # ==================================================================
    with tab_triage:
        session_flagged = st.session_state.get("session_flagged_transactions", [])
        if session_flagged:
            st.subheader("Newly Flagged From Analyse Transaction")
            st.dataframe(pd.DataFrame(session_flagged), width="stretch", hide_index=True)
            if st.button("Clear Session Flagged Alerts"):
                st.session_state["session_flagged_transactions"] = []
                st.rerun()
            st.markdown("---")

        st.subheader("Click Any Flagged Transaction to Inspect Why It Fired")
        flagged_df = results_df[results_df["is_flagged"] == 1].sort_values(
            "reconstruction_error", ascending=False
        )

        if flagged_df.empty:
            st.success("No alerts at this threshold. Switch to 'Catch More Frauds' above to inspect borderline cases.")
        else:
            fc1, fc2 = st.columns(2)
            with fc1:
                tier_pick = st.selectbox(
                    "Filter by Risk Tier",
                    options=["All", "Critical (>=5x)", "High (2x-5x)", "Elevated (1x-2x)"],
                    index=0,
                )
            with fc2:
                if "actual_label" in flagged_df.columns:
                    gt_pick = st.selectbox(
                        "Filter by Ground Truth",
                        options=["All", "Fraud", "Normal"],
                        index=0,
                    )
                else:
                    gt_pick = "All"

            filtered = flagged_df.copy()
            if tier_pick and tier_pick != "All":
                filtered = filtered[filtered["risk_tier"] == tier_pick]
            if gt_pick and gt_pick != "All" and "actual_label" in filtered.columns:
                filtered = filtered[filtered["actual_label"] == gt_pick]

            show_cols = [
                c
                for c in [
                    "transaction_id",
                    "risk_tier",
                    "Amount",
                    "reconstruction_error",
                    "error_to_threshold_ratio",
                    "actual_label",
                    "top_contributing_features",
                ]
                if c in filtered.columns
            ]

            event = st.dataframe(
                filtered[show_cols].reset_index(drop=True),
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                height=310,
            )

            st.download_button(
                label="⬇️ Export Flagged Queue CSV",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="flagged_transactions.csv",
                mime="text/csv",
            )

            selected_rows = event.selection.rows if hasattr(event, "selection") else []
            if selected_rows:
                picked_id = int(filtered.iloc[selected_rows[0]]["transaction_id"])
            elif not filtered.empty:
                picked_id = int(filtered.iloc[0]["transaction_id"])
            else:
                picked_id = None

            if picked_id is not None:
                st.markdown("---")
                _render_visual_tx_deep_dive(
                    detector, bundle, tx_id=picked_id, threshold=active_threshold, palette=palette
                )

    # ==================================================================
    # TAB 4: MODEL SHOWDOWN
    # ==================================================================
    with tab_models:
        st.subheader("Autoencoder vs. Isolation Forest vs. One-Class SVM")
        comp_csv = REPORTS_DIR / "model_comparison.csv"
        if comp_csv.exists():
            comp_df = pd.read_csv(comp_csv)
            best_roc = comp_df.loc[comp_df["roc_auc"].idxmax()]
            best_pr = comp_df.loc[comp_df["pr_auc"].idxmax()]
            m1, m2, m3 = st.columns(3)
            m1.metric("Top Ranking Accuracy (ROC-AUC)", f"{best_roc['roc_auc']:.4f}", str(best_roc["model_name"]))
            m2.metric("Top Precision-Recall (PR-AUC)", f"{best_pr['pr_auc']:.4f}", str(best_pr["model_name"]))
            m3.metric("Feature-Level Explainability", "Built-In", "Per-feature reconstruction error")

            st.plotly_chart(plot_model_comparison(comp_df, palette=palette), width="stretch")

            compact_cols = [
                c
                for c in ["model_name", "tp", "actual_fraud", "fp", "precision", "recall", "roc_auc", "pr_auc"]
                if c in comp_df.columns
            ]
            st.dataframe(comp_df[compact_cols], width="stretch", hide_index=True)

        history = _load_json_if_exists(DEFAULT_MODEL_DIR / "training_history.json")
        if history:
            st.plotly_chart(plot_training_history(history, palette=palette), width="stretch")
