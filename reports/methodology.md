# Methodology: Unsupervised Credit Card Fraud Detection Using Autoencoders

## 1. Problem Statement & Unsupervised Rationale

Payment fraud presents two structural challenges for supervised machine learning:

1. **Extreme class imbalance:** In the ULB / Kaggle Credit Card Fraud Detection benchmark (`284,807` transactions), only `492` events (`0.1727%`) are fraudulent (`Class = 1`).
2. **Evolving & scarce attack labels:** Supervised classifiers require verified historical fraud labels and risk overfitting to past attack signatures, missing novel fraud behaviors.

To address both constraints, this project frames fraud detection as **unsupervised anomaly detection**. Rather than learning a decision boundary between known fraud and normal transactions, a neural autoencoder is trained **exclusively on normal transactions** to compress and reconstruct legitimate spending manifolds. When an unusual transaction arrives at inference time, it deviates from the learned normal manifold and yields a higher reconstruction error $E(x)$.

---

## 2. Dataset Characteristics & Exploratory Findings

Exploratory analysis (`notebooks/01_eda.ipynb`) on the 284,807-transaction dataset (`V1`–`V28` PCA-anonymized features plus `Amount`, `Class`) established:

- **Completeness:** Zero missing values; `9,144` exact duplicate feature rows (retained to preserve realistic transaction frequency in unsupervised density estimation).
- **Amount skewness:** Normal transaction amounts have median `22.00`, mean `88.29`, and maximum `25,691.16`; fraudulent transactions have median `9.25`, mean `122.21`, and maximum `2,125.87`. Because `Amount` spans orders of magnitude compared to unit-scale PCA features, standard min-max or uncentered scaling would distort reconstruction error.
- **Feature separability:** Standardized mean-shift analysis ($\lvert \mu_{\text{fraud}} - \mu_{\text{normal}} \rvert / \sigma_{\text{normal}}$) revealed strong shifts in `V17` (`8.91`), `V14` (`7.79`), `V12` (`6.63`), `V10` (`5.45`), `V16` (`4.91`), `V3` (`4.83`), and `V7` (`4.73`).

---

## 3. Data Integrity & Leakage-Safe Preprocessing

A strict design invariant governs the entire pipeline (`src/data_preprocessing.py`): **fraud labels (`Class`) must never influence feature selection, scaling parameters, model weights, or threshold selection.**

### Splitting Protocol
1. **Stratified test holdout (20%):** `56,962` transactions (`56,864` normal, `98` fraud) are reserved strictly for final post-hoc evaluation.
2. **Stratified train/validation split (60% / 20%):** From the remaining 80%, `60%` goes to the training pool and `20%` to the validation pool.
3. **Normal-only filtering:** All `394` fraud rows in the train and validation pools are removed before preprocessing fits, leaving:
   - `train_normal`: `170,588` normal transactions
   - `val_normal`: `56,863` normal transactions

### Scaling & Validation Safeguards
- A scikit-learn `Pipeline` (`SimpleImputer(strategy="median")` + `RobustScaler()`) is fitted **exclusively** on `train_normal` and persisted to `models/saved/preprocessor.joblib`.
- `RobustScaler` centers by median and scales by interquartile range (IQR), preventing rare legitimate high-value transactions from compressing normal variance.
- Schema validation (`load_and_validate_csv`) checks column presence, numeric coercion, infinity replacement, and explicitly asserts `Class` is absent from `feature_names` before inference or training.

---

## 4. Autoencoder Architecture & Training

Implemented in PyTorch (`models/autoencoder.py`), `FraudAutoencoder` uses a symmetric undercomplete MLP bottleneck:

$$\text{Input } (29) \rightarrow 24 \rightarrow 12 \rightarrow \text{Latent } (6) \rightarrow 12 \rightarrow 24 \rightarrow \text{Reconstruction } (29)$$

- **Activations & Regularization:** `ReLU` activations with `Dropout(0.1)` in hidden layers to discourage trivial identity memorization.
- **Loss & Optimization:** Mean Squared Error (MSE) reconstruction objective optimized with `AdamW` (`lr = 1e-3`, `weight_decay = 1e-5`), batch size `512`, `ReduceLROnPlateau` scheduling (`factor = 0.5`, `patience = 2`), and early stopping (`patience = 6`) monitored strictly on `val_normal` MSE.
- **Convergence:** Over 35 epochs with fixed random seed `42`, training MSE decreased smoothly from `1.6231` to `0.8967`, and normal validation MSE decreased from `1.4085` to `0.7723`.

For any transaction $x \in \mathbb{R}^n$, the anomaly score is the mean squared reconstruction error:

$$E(x) = \frac{1}{n} \sum_{i=1}^{n} (x_i - \hat{x}_i)^2$$

---

## 5. Reproducible Threshold Calibration

Selecting a decision threshold $T$ on test labels would introduce target leakage. Instead, `src/threshold.py` computes candidate thresholds solely from the `56,863` normal validation errors:

- **Percentile cutoffs:** `p95` (`1.5363`), `p97.5` (`2.5706`), **`p99` (`5.2954`, default)**, and `p99.5` (`9.1919`).
- **Parametric / robust dispersion cutoffs:** `mean+2std` (`12.7741`), `mean+3std` (`18.7751`), and `median+3mad` (`1.2542`).

A 99th-percentile cutoff (`p99`) targets a ~`1.0%` false-positive review rate on unseen normal traffic (`1.0007%` observed on `val_normal`, `1.1850%` total flag rate on held-out test). Crucially, a `p99` threshold bounds the expected normal alert rate—it does **not** imply 99% fraud detection accuracy. Adjusting from `p95` to `mean+3std` smoothly trades recall (`89.80%` down to `33.67%`) against precision (`2.97%` up to `23.08%`), letting fraud operations teams align alert volume to analyst capacity.

---

## 6. Benchmark Comparison & Explainability

### Comparison with Isolation Forest and One-Class SVM
Evaluated on the same `56,962` held-out transactions at matched `p99` normal-validation calibration (`src/model_comparison.py`):

- **Autoencoder:** `ROC-AUC = 0.9579`, `PR-AUC = 0.1812`, `Recall = 0.6837` (`67/98`), `Precision = 0.0993`, `F1 = 0.1734`.
- **Isolation Forest:** `ROC-AUC = 0.9515`, `PR-AUC = 0.1189`, `Recall = 0.5816` (`57/98`), `Precision = 0.0866`, `F1 = 0.1508`.
- **One-Class SVM (20k normal subsample):** `ROC-AUC = 0.9567`, `PR-AUC = 0.1341`, `Recall = 0.6939` (`68/98`), `Precision = 0.1035`, `F1 = 0.1801`.

The Autoencoder delivers the strongest overall ranking separation (`ROC-AUC` and `PR-AUC`) while training cleanly on the full 170k+ normal dataset.

### Feature-Level Explainability
For each transaction, `src/predict.py` retains the per-feature squared error vector $(x_i - \hat{x}_i)^2$ alongside the aggregate MSE $E(x)$, distance above threshold $(E(x) - T)$, and excess ratio $(E(x) / T)$. The Streamlit dashboard ranks the top contributing features by percentage share of total squared error so reviewers can inspect which dimensions drove the alert.

---

## 7. Limitations & Responsible Scope

1. **Anomaly $\neq$ Confirmed Fraud:** High reconstruction error identifies statistical novelty (e.g., rare high-`Amount` legitimate purchases), not proof of fraud.
2. **Decision-Support Prototype:** This system is an academic prototype designed to prioritize transactions for human review; it must **not** be deployed to automatically block customer cards.
3. **Anonymized Features:** Because `V1`–`V28` are PCA projections, feature-level error attribution explains geometric deviation rather than human-readable merchant or behavioral causes.
