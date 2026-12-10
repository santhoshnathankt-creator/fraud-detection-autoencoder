# Fraud Detection Using Autoencoders

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fraud-detection-autoencoder-bsag7pblwnrscxxazs9yin.streamlit.app/)

**Live Interactive Dashboard:** https://fraud-detection-autoencoder-bsag7pblwnrscxxazs9yin.streamlit.app/

An end-to-end, leakage-safe **unsupervised anomaly detection** system for credit card fraud detection built with **PyTorch**, **scikit-learn**, and **Streamlit**. The autoencoder is trained exclusively on normal transactions (`Class = 0`), calibrates its anomaly threshold solely on normal validation reconstruction errors, benchmarks against **Isolation Forest** and **One-Class SVM**, and provides an interactive dashboard with feature-level reconstruction error explanations.

> **Scope Note:** This is an academic decision-support prototype that flags anomalous transactions for analyst review. It is not intended to automatically block transactions in production.

---

## Key Results (Held-Out Test Set: 56,962 Transactions, 98 Frauds)

| Model | Calibration | Precision | Recall | F1 | ROC-AUC | PR-AUC | Fraud Caught | Flagged |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Autoencoder (PyTorch)** | `p99` normal val (`T = 5.2954`) | 0.0993 | 0.6837 | 0.1734 | **0.9579** | **0.1812** | 67 / 98 | 675 |
| Isolation Forest (200 trees) | `p99` normal val | 0.0866 | 0.5816 | 0.1508 | 0.9515 | 0.1189 | 57 / 98 | 658 |
| One-Class SVM (RBF, 20k train) | `p99` normal val | **0.1035** | **0.6939** | **0.1801** | 0.9567 | 0.1341 | 68 / 98 | 657 |

---

## Repository Structure

```text
Fraud_Detection_Autoencoder/
├── app/
│   ├── app.py                  # Streamlit entrypoint
│   ├── dashboard.py            # Dashboard workflow, upload validation & tabs
│   └── components.py           # Plotly visualizations & KPI cards
├── data/
│   ├── raw/                    # Raw dataset (creditcard.csv downloaded here)
│   └── processed/              # Held-out demo sample (sample_test.csv)
├── models/
│   ├── autoencoder.py          # FraudAutoencoder PyTorch architecture & checkpointing
│   └── saved/                  # Trained checkpoint, scaler, threshold & loss history
├── notebooks/
│   └── 01_eda.ipynb            # Exploratory data analysis notebook
├── reports/
│   ├── evaluation_report.md    # Held-out metrics, confusion matrix & threshold table
│   ├── methodology.md          # 2–3 page methodology & design rationale
│   ├── autoencoder_eval.json   # Machine-readable evaluation & threshold trade-offs
│   ├── model_comparison.csv    # Benchmark comparison table
│   └── model_comparison.json   # Benchmark comparison metadata
├── src/
│   ├── data_preprocessing.py   # CSV validation, strict label separation & scaling
│   ├── train.py                # Dataset acquisition, training & artifact saving
│   ├── threshold.py            # Normal-validation threshold selection & diagnostics
│   ├── predict.py              # Reusable scoring & per-feature error explanations
│   ├── evaluate.py             # Held-out classification & ranking metrics
│   └── model_comparison.py     # Isolation Forest & One-Class SVM benchmark
├── tests/
│   ├── test_preprocessing.py   # Schema validation & zero-leakage unit tests
│   ├── test_pipeline.py        # End-to-end train, threshold, predict & explain tests
│   └── test_app_integration.py # Dashboard & Plotly component tests
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Setup & Installation

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

### 1. Train the Autoencoder & Calibrate Threshold
Downloads the ULB Credit Card Fraud Detection dataset (`OpenML 1597`) if `data/raw/creditcard.csv` is missing, fits `RobustScaler` and the PyTorch Autoencoder strictly on normal transactions, selects the `p99` threshold on normal validation errors, and saves artifacts to `models/saved/`:

```bash
python -m src.train
```

Optional CLI flags:
```bash
python -m src.train --epochs 35 --batch-size 512 --threshold-strategy p99 --scaler robust
```

### 2. Run Unsupervised Model Comparison
Evaluates the trained Autoencoder alongside **Isolation Forest** and **One-Class SVM** using identical normal-only training discipline:

```bash
python -m src.model_comparison
```

### 3. Open or Launch the Streamlit Dashboard

- **Live Deployed App:** https://fraud-detection-autoencoder-bsag7pblwnrscxxazs9yin.streamlit.app/
- **Run Locally:**

```bash
streamlit run app/app.py
```

Dashboard capabilities:
- **Mode A (Manual Transaction Analysis) & Mode B (Sample Transaction Testing):** Enter a transaction amount with a real held-out profile or custom CSV, or select real held-out normal and anomalous samples and run the trained Autoencoder.
- **Batch Scan & Outcomes:** Load the preloaded held-out test sample (`data/processed/sample_test.csv`) or upload any validated transaction CSV (`data/processed/kaggle_demo_labeled.csv`, `kaggle_demo_unlabeled.csv`, `kaggle_demo_mini_20.csv`).
- **Alert Sensitivity & Themes:** Switch between sensitivity modes (`Catch More Frauds`, `Balanced (Recommended)`, `Fewer False Alarms`, `Custom`) and color themes (`Amber Terminal`, `Emerald Vault`, `Editorial Warm Stone`).
- **Explainability & Triage:** Inspect the anomaly score gauge, actual vs. expected reconstruction comparison, clickable flagged alert queue with CSV export, and 3-model benchmark.

### 4. Run Automated Tests

```bash
pytest -v
```

---

## Data Integrity Guarantees

- **Zero training leakage:** Fraud rows (`Class == 1`) are stripped from both training (`170,588` normal rows) and validation (`56,863` normal rows) before fitting `RobustScaler`, training weights, or selecting the threshold.
- **Schema enforcement:** `load_and_validate_csv` validates required features, rejects empty/malformed CSVs or invalid label values, and asserts `Class` can never enter the feature matrix.
- **Full documentation:** See [reports/methodology.md](reports/methodology.md) and [reports/evaluation_report.md](reports/evaluation_report.md).
