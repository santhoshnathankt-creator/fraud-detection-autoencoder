"""Streamlit application entrypoint for Unsupervised Fraud Detection."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure repository root is importable when launched via `streamlit run app/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.dashboard import render_dashboard  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="Fraud Detection Autoencoder",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    render_dashboard()


if __name__ == "__main__":
    main()
