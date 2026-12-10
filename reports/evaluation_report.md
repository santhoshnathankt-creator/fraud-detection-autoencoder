# Evaluation Report — Unsupervised Fraud Detection Autoencoder

## 1. Dataset & Label Discipline Summary

- **Dataset:** ULB / Kaggle Credit Card Fraud Detection (`data/raw/creditcard.csv`, OpenML ID `1597`)
- **Total rows:** 284,807 transactions across 29 numeric features (`V1`–`V28`, `Amount`) + binary `Class` label
- **Class balance:** 284,315 normal (`99.8273%`) vs. 492 fraud (`0.1727%`)
- **Data integrity:** Zero missing values; 394 fraud transactions occurring in the train/validation pools were strictly excluded before fitting the scaler, training the autoencoder, or calibrating the threshold.

| Split | Normal (`Class = 0`) | Fraud (`Class = 1`) | Total | Role |
|---|---:|---:|---:|---|
| Train (Normal Only) | 170,588 | 0 | 170,588 | Fit `RobustScaler` + train models |
| Validation (Normal Only) | 56,863 | 0 | 56,863 | Early stopping + threshold selection |
| Held-Out Test | 56,864 | 98 | 56,962 | Final unbiased evaluation only |

---

## 2. Autoencoder Primary Operating Point (`p99` Normal Validation Threshold)

- **Selected threshold strategy:** 99th percentile of normal validation MSE (`T = 5.2954`, normal validation flag rate `1.0007%`)
- **Test transactions flagged:** `675 / 56,962` (`1.1850%`)
- **Known fraud cases caught (TP):** `67 / 98` (`68.37%` recall)
- **Missed fraud cases (FN):** `31`
- **False positives (FP):** `608`
- **True negatives (TN):** `56,256`
- **Precision:** `0.0993`
- **Recall:** `0.6837`
- **F1 Score:** `0.1734`
- **ROC-AUC:** `0.9579`
- **PR-AUC (Average Precision):** `0.1812`

Because fraud prevalence is `0.1720%` in the held-out test set, flagging `1.1850%` of transactions concentrates `68.37%` of all fraud into ~`1.19%` of analyst review volume (a ~57.7x enrichment over random sampling).

---

## 3. Threshold Trade-off Analysis (Post-Hoc Held-Out Evaluation)

Thresholds below were determined strictly from normal validation reconstruction errors (`n = 56,863`). Held-out test metrics are reported only to illustrate operational precision/recall trade-offs:

| Candidate | Threshold `T` | Val Normal Flag Rate | Test Flagged | TP (Caught) | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `median+3mad` | 1.2542 | 7.27% | 4,244 | 89 | 4,155 | 9 | 0.0210 | 0.9082 | 0.0410 |
| `p95` | 1.5363 | 5.00% | 2,965 | 88 | 2,877 | 10 | 0.0297 | 0.8980 | 0.0575 |
| `p97.5` | 2.5706 | 2.50% | 1,525 | 83 | 1,442 | 15 | 0.0544 | 0.8469 | 0.1023 |
| **`p99` (Default)** | **5.2954** | **1.00%** | **675** | **67** | **608** | **31** | **0.0993** | **0.6837** | **0.1734** |
| `p99.5` | 9.1919 | 0.50% | 362 | 55 | 307 | 43 | 0.1519 | 0.5612 | 0.2391 |
| `mean+2std` | 12.7741 | 0.33% | 238 | 42 | 196 | 56 | 0.1765 | 0.4286 | 0.2500 |
| `mean+3std` | 18.7751 | 0.23% | 143 | 33 | 110 | 65 | 0.2308 | 0.3367 | 0.2739 |

---

## 4. Model Comparison (Autoencoder vs. Isolation Forest vs. One-Class SVM)

All three unsupervised detectors were trained exclusively on normal training data (`Class == 0`), calibrated to the 99th percentile (`p99`) of normal validation scores, and evaluated on the identical 56,962-transaction held-out test set:

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Caught (TP / 98) | FP | Flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Autoencoder (PyTorch)** | 0.0993 | 0.6837 | 0.1734 | **0.9579** | **0.1812** | 67 / 98 | 608 | 675 |
| Isolation Forest (200 trees) | 0.0866 | 0.5816 | 0.1508 | 0.9515 | 0.1189 | 57 / 98 | 601 | 658 |
| One-Class SVM (RBF, 20k train subsample) | **0.1035** | **0.6939** | **0.1801** | 0.9567 | 0.1341 | 68 / 98 | 589 | 657 |

### Key Conclusions
1. **Superior ranking quality:** The Autoencoder achieves the highest overall `ROC-AUC` (`0.9579`) and `PR-AUC` (`0.1812`, outperforming One-Class SVM by `+35.1%` and Isolation Forest by `+52.4%` relative PR-AUC).
2. **Scalability & Explainability:** Unlike One-Class SVM (whose RBF kernel required subsampling to 20,000 normal rows due to quadratic memory/time complexity), the Autoencoder scales linearly to all 170,588 normal transactions and decomposes every anomaly score into per-feature squared reconstruction errors for analyst triage.
3. **Comparable operating point:** At the `p99` normal-validation cutoff, One-Class SVM catches 1 additional fraud case (68 vs. 67), while the Autoencoder maintains higher ranking precision across high-score thresholds (`PR-AUC = 0.1812`).
