# Credit Card Fraud Detection: SMOTE Study

An empirical comparison of **with vs. without SMOTE** across six supervised classifiers—plus two unsupervised anomaly-detection baselines—on the highly imbalanced ULB Credit Card Fraud Detection dataset using **time-based splits** and **validation-set threshold tuning**.

## Key Findings

- **Default threshold:** Applying SMOTE increased recall for all six models (`+0.095` to `+0.446`), but collapsed precision (`-0.144` to `-0.951`) and hurt F1 in five of six models (Random Forest was nearly flat at `+0.004`).
- **Ranking quality (PR-AUC):** SMOTE clearly improved test PR-AUC only for **Logistic Regression** (`+0.058`) and **AdaBoost** (`+0.185`). It was roughly flat for **Random Forest** (`+0.002`) and reduced PR-AUC for **Linear SVC** (`-0.153`), **Decision Tree** (`-0.187`), and **KNN** (`-0.199`).
- **Threshold tuning:** Tuning the decision threshold on the validation set (maximizing F1) recovered most of the precision lost under SMOTE, while still leaving models trained **without SMOTE** stronger on Linear SVC, KNN, Decision Tree, and Random Forest.
- **Best model (by validation PR-AUC):** **Linear SVC without SMOTE** (`Valid PR-AUC = 0.780`, `Test PR-AUC = 0.801`, tuned `Precision = 0.944`, `Recall = 0.689`, `F1 = 0.797`).
- **Notable runner-up on test:** **Random Forest without SMOTE** achieved the highest test tuned F1 (`0.828`, `TP = 53`, `FP = 1`, `FN = 21`) and ROC-AUC (`0.986`), with `Valid PR-AUC = 0.777`.
- **Unsupervised baselines:** Isolation Forest (`PR-AUC = 0.036`) and KMeans distance (`PR-AUC = 0.051`) substantially underperformed supervised models despite high ROC-AUC (`~0.95–0.96`).

> **Note:** The validation set contains only **57 frauds** and the test set contains **74 frauds**, so small metric differences between top models should be interpreted cautiously.

## Repository Structure

```text
Fraud-detection-SMOTE-study/
├── credit-card-fraud-detectionf.ipynb   # Full EDA, SMOTE comparison, baselines & plots (Kaggle Python 3.13)
├── requirements.txt                     # Python package dependencies
├── .gitignore                           # Ignores venvs, checkpoints, CSVs, and credentials
├── LICENSE                              # MIT License
└── README.md
```

## Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection (`mlg-ulb/creditcardfraud`)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Raw shape:** `284,807` transactions × `31` numeric columns (`Time`, PCA components `V1`–`V28`, `Amount`, and binary target `Class`).
- **Cleaning:** `0` missing values; `1,081` exact duplicate rows removed → **`283,726` unique rows** (`283,253` legitimate / `99.833%`, `473` frauds / `0.167%`).
- **Download:** The notebook downloads `creditcard.csv` automatically via `kagglehub.dataset_download("mlg-ulb/creditcardfraud")`. Raw CSV files are excluded from Git via `.gitignore`.

## Methodology

1. **Exploratory Data Analysis** (80/20 time-ordered split: `226,980` train / `399` frauds, `56,746` test / `74` frauds):
   - Examines class imbalance, `Amount` (raw & `log1p`), hourly transaction volume and fraud rate, two-sample KS statistics for `V1`–`V28`, feature distributions, and correlations with `Class`.
   - Identifies `V14`, `V10`, `V12`, `V11`, and `V4` as the strongest KS-separating features.
2. **Modelling Setup** (60/20/20 chronological split on deduplicated data sorted by `Time`):
   - **Train:** `170,235` rows (`342` frauds, `0.201%`)
   - **Validation:** `56,745` rows (`57` frauds, `0.100%`)
   - **Test:** `56,746` rows (`74` frauds, `0.130%`)
   - **Features:** `29` columns (`V1`–`V28` and `Amount`; `Time` and `Class` dropped).
   - **Preprocessing (leakage-free):** `StandardScaler` fit on training data only; `SMOTE(random_state=42)` applied only to the scaled training set (`{0: 169,893, 1: 342}` → `{0: 169,893, 1: 169,893}`).
3. **Evaluation:**
   - Primary metric: **PR-AUC** (average precision), alongside ROC-AUC, Precision, Recall, F1, TP, FP, and FN.
   - Compares **default** decision thresholds (`model.predict`) against **validation-tuned** thresholds maximizing F1 on `precision_recall_curve`.
   - Benchmarks two unsupervised baselines (`IsolationForest` and `KMeans(n_clusters=8)` minimum centroid distance) fit on `X_train_s` with validation-tuned thresholds.

## Results

### Supervised Models — Default Threshold

| Model | Data | Valid PR-AUC | Test PR-AUC | ROC-AUC | Precision | Recall | F1 | TP | FP | FN |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | Without SMOTE | 0.643 | 0.696 | 0.972 | 0.731 | 0.514 | 0.603 | 38 | 14 | 36 |
| Logistic Regression | With SMOTE | 0.774 | 0.754 | 0.981 | 0.044 | 0.892 | 0.083 | 66 | 1444 | 8 |
| Linear SVC | Without SMOTE | **0.780** | **0.801** | 0.964 | 1.000 | 0.432 | 0.604 | 32 | 0 | 42 |
| Linear SVC | With SMOTE | 0.573 | 0.648 | 0.980 | 0.049 | 0.878 | 0.093 | 65 | 1260 | 9 |
| KNN | Without SMOTE | 0.683 | 0.743 | 0.892 | 0.947 | 0.730 | 0.824 | 54 | 3 | 20 |
| KNN | With SMOTE | 0.411 | 0.544 | 0.918 | 0.370 | 0.824 | 0.510 | 61 | 104 | 13 |
| Decision Tree | Without SMOTE | 0.527 | 0.569 | 0.845 | 0.836 | 0.689 | 0.756 | 51 | 10 | 23 |
| Decision Tree | With SMOTE | 0.261 | 0.382 | 0.889 | 0.076 | 0.811 | 0.140 | 60 | 725 | 14 |
| Random Forest | Without SMOTE | 0.777 | 0.784 | 0.986 | 0.980 | 0.662 | 0.790 | 49 | 1 | 25 |
| Random Forest | With SMOTE | 0.746 | 0.787 | 0.964 | 0.836 | 0.757 | 0.794 | 56 | 11 | 18 |
| AdaBoost | Without SMOTE | 0.439 | 0.494 | 0.963 | 0.702 | 0.446 | 0.545 | 33 | 14 | 41 |
| AdaBoost | With SMOTE | 0.734 | 0.678 | 0.974 | 0.046 | 0.865 | 0.088 | 64 | 1314 | 10 |

### Supervised Models — Validation-Tuned Threshold

| Model | Data | Valid PR-AUC | Test PR-AUC | ROC-AUC | Precision | Recall | F1 | TP | FP | FN |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | Without SMOTE | 0.643 | 0.696 | 0.972 | 0.735 | 0.676 | 0.704 | 50 | 18 | 24 |
| Logistic Regression | With SMOTE | 0.774 | 0.754 | 0.981 | 0.942 | 0.662 | 0.778 | 49 | 3 | 25 |
| Linear SVC | Without SMOTE | **0.780** | **0.801** | 0.964 | 0.944 | 0.689 | 0.797 | 51 | 3 | 23 |
| Linear SVC | With SMOTE | 0.573 | 0.648 | 0.980 | 0.676 | 0.649 | 0.662 | 48 | 23 | 26 |
| KNN | Without SMOTE | 0.683 | 0.743 | 0.892 | 0.947 | 0.730 | 0.824 | 54 | 3 | 20 |
| KNN | With SMOTE | 0.411 | 0.544 | 0.918 | 0.663 | 0.797 | 0.724 | 59 | 30 | 15 |
| Decision Tree | Without SMOTE | 0.527 | 0.569 | 0.845 | 0.831 | 0.662 | 0.737 | 49 | 10 | 25 |
| Decision Tree | With SMOTE | 0.261 | 0.382 | 0.889 | 0.505 | 0.716 | 0.592 | 53 | 52 | 21 |
| Random Forest | Without SMOTE | 0.777 | 0.784 | 0.986 | 0.981 | 0.716 | **0.828** | 53 | 1 | 21 |
| Random Forest | With SMOTE | 0.746 | 0.787 | 0.964 | 0.900 | 0.730 | 0.806 | 54 | 6 | 20 |
| AdaBoost | Without SMOTE | 0.439 | 0.494 | 0.963 | 0.833 | 0.405 | 0.545 | 30 | 6 | 44 |
| AdaBoost | With SMOTE | 0.734 | 0.678 | 0.974 | 0.909 | 0.541 | 0.678 | 40 | 4 | 34 |

### Change Caused by SMOTE (With minus Without)

| Model | PR-AUC (Default) | Recall (Default) | Precision (Default) | F1 (Default) | F1 (Tuned) | Recall (Tuned) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | +0.058 | +0.378 | -0.687 | -0.520 | +0.074 | -0.014 |
| Linear SVC | -0.153 | +0.446 | -0.951 | -0.511 | -0.135 | -0.041 |
| KNN | -0.199 | +0.095 | -0.578 | -0.314 | -0.101 | +0.068 |
| Decision Tree | -0.187 | +0.122 | -0.760 | -0.616 | -0.145 | +0.054 |
| Random Forest | +0.002 | +0.095 | -0.144 | +0.004 | -0.022 | +0.014 |
| AdaBoost | +0.185 | +0.419 | -0.656 | -0.457 | +0.133 | +0.135 |

### Unsupervised Baselines (Validation-Tuned Threshold)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | TP | FP | FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 0.036 | 0.952 | 0.059 | 0.446 | 0.104 | 33 | 525 | 41 |
| KMeans distance | 0.051 | 0.958 | 0.078 | 0.419 | 0.131 | 31 | 367 | 43 |

### Training Runtime (from original Kaggle run)

| Model | Without SMOTE | With SMOTE |
| :--- | ---: | ---: |
| Logistic Regression | 1s | 3s |
| Linear SVC | 1s | 2s |
| Decision Tree | 8s | 17s |
| Random Forest | 64s | 120s |
| KNN | 88s | 176s |
| AdaBoost | 152s | 336s |

## How to Run

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd Fraud-detection-SMOTE-study
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   ```
   - **Windows (PowerShell):**
     ```powershell
     .venv\Scripts\Activate.ps1
     pip install -r requirements.txt
     ```
   - **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     pip install -r requirements.txt
     ```

3. **Run the notebook**
   ```bash
   jupyter notebook credit-card-fraud-detectionf.ipynb
   ```
   > **Dataset access:** The notebook uses `kagglehub` to download `mlg-ulb/creditcardfraud`. Configure Kaggle credentials only if prompted, and never commit `kaggle.json` to Git. Expect roughly **15 minutes** on CPU to re-run all training cells end-to-end (mostly KNN and AdaBoost).

## Limitations & Notes

- **Small fraud counts:** Only 57 validation frauds and 74 test frauds limit statistical certainty when comparing closely ranked models.
- **Precomputed PCA features:** `V1`–`V28` come from PCA applied by the original dataset authors before any chronological split.
- **EDA vs. modelling split:** EDA uses an 80/20 split, while modelling re-splits 60/20/20, meaning EDA plots include rows later used for validation (not test).
- **Notebook reproducibility:** `LinearSVC()` does not set `random_state`; the "Top two features together" scatter cell (`In [19]`) plots `ks.index[2:4]` (`V12` and `V11`) rather than the top two KS features (`V14` and `V10`).
- **Original environment:** Saved notebook outputs were generated on Kaggle with Python `3.13.18` (no GPU). Exact library versions from the Kaggle container are not pinned; `requirements.txt` uses compatible lower/major bounds.

## License

This repository's code and notebook are released under the [MIT License](LICENSE). The underlying Credit Card Fraud Detection dataset (`mlg-ulb/creditcardfraud`) is not included in this repository and remains subject to its own license terms on Kaggle.
