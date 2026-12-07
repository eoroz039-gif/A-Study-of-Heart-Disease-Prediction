# A-Study-of-Heart-Disease-Prediction

**Course:** ECE 16 — Data Science for Engineering Applications (UC Riverside)  
**Authors:** Noel Chavez, Emilio Orozco, Dylan Tucker  
**Date:** December 2, 2026  

---

## Overview
Heart disease remains a leading cause of mortality worldwide, and clinical diagnosis relies on evaluating multiple physiological variables simultaneously. This project explores machine learning models to provide early and accurate heart disease risk estimation using tabular patient records, allowing for timely preventative intervention.

---

## Dataset
* **Source:** [UCI Machine Learning Repository — Heart Disease Dataset (Cleveland Clinic Foundation subset)](https://uci.edu)
* **Structure:** 303 total patient records (302 complete rows after cleaning) across 14 variables (13 independent clinical features and 1 target variable `num` representing diagnosis stages 0–4).
* **Key Findings from Exploratory Data Analysis:**
  * **Strongest Positive Correlations with `num`:** `ca` (0.52), `thal` (0.51), `oldpeak` (0.50), `cp` (0.40), and `exang` (0.39).
  * **Strongest Negative Correlation with `num`:** `thalach` (-0.42), indicating lower maximum heart rate aligns with higher disease presence.
  * **Low Direct Linear Correlation:** `chol` (0.066) and `fbs` (0.049) showed minimal standalone linear correlation compared to exercise stress-test metrics.

---

## Technologies & Libraries
* **Data Handling & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `ucimlrepo`
* **Machine Learning & Preprocessing:** `scikit-learn` (`StandardScaler`, `PCA`, `train_test_split`, `LinearRegression`, `KNeighborsClassifier`, `KMeans`)
* **Deep Learning:** `tensorflow`, `keras` (`Sequential`, `Dense`, `to_categorical`)

---

## Methodology & Models
We evaluated three distinct modeling approaches to compare linear baselines against non-linear and instance-based classification:

| Model | Task Type | Key Parameters / Setup | Role in Study |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | Regression | PCA components, `X = df.drop(['num'])`, `y = (num > 0)` | Baseline test for linear fit |
| **Multi-Layer Perceptron (MLP)** | Classification | Sequential Dense layers, ReLU/Softmax, high epoch count | Capture complex non-linear patterns |
| **K-Nearest Neighbors (KNN)** | Classification | Distance-based (`StandardScaler` features), tuned `k` | Non-parametric neighbor matching (Best overall) |

---

## Results Summary

### 1. K-Nearest Neighbors (Best Performing Model)
* **Standard KNN (with `StandardScaler`):**
  * **Accuracy:** `88.33%`
  * **Precision:** `0.88` | **Recall:** `0.88` | **F1-Score:** `0.88`
  * **MSE:** `0.117` | **R²:** `0.514`
* **KNN with PCA:** Accuracy dropped to `75.00%`, confirming that retaining the scaled feature space outperformed dimensionality reduction for distance-based matching.

### 2. Multi-Layer Perceptron (MLP)
* **Stabilized Run (High Epochs):**
  * **Accuracy:** `83.33%` | **Precision:** `0.84` | **Recall:** `0.85` | **F1-Score:** `0.83`
* **Peak Run (Non-reproducible):** Achieved up to `91.67%` accuracy, though higher epoch training was required to maintain stability across runs.

### 3. Linear Regression (Baseline)
* **Regression with PCA:**
  * **MSE:** `0.103` | **R²:** `0.571`
  * Removing negatively correlated variables degraded performance compared to keeping the full feature set.

---

## Limitations & Future Work
* **Limitations:** The small sample size (302 complete records) from a single geographic region (Cleveland) limits broader clinical generalizability.
* **Next Steps:**
  * Combine additional UCI Heart Disease sub-datasets (Hungarian, Switzerland, and VA Long Beach) to expand training data.
  * Apply systematic hyperparameter tuning and cross-validation to improve recall for high-risk patients.

---

## Repository Structure
```text
├── data/               # Cleaned Cleveland Heart Disease dataset
├── notebooks/          # Jupyter notebooks for EDA, PCA, and model training
├── src/                # Python scripts for preprocessing and evaluation
└── README.md           # Project documentation
```
