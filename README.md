# Mitigating Studio Risk Through Pre-Release Box Office Prediction

A comparative machine learning evaluation testing whether pre-release film metadata can predict commercial success-defined as achieving at least a **2.5x** return on production budget-prior to theatrical release.

---

## Project Overview

Film production requires substantial upfront capital before audience reception or opening-weekend figures are known. Rather than relying on post-release indicators (such as early ticket sales, critic scores, or social media buzz), this project evaluates classification models trained strictly on pre-release attributes:

* **Target Definition:** Films with `revenue / budget >= 2.5` are labeled **Hit** (`n = 287`); films below `2.5x` are labeled **Flop** (`n = 328`).
* **Data Filtering:** From **1,373,386** raw TMDB records, filtering to released, English-language, U.S.-produced theatrical films (2015–2025) with verified budgets and revenues above `$1,000` yields **615** complete records.
* **Feature Engineering:** Constructed **46** pre-release features, including raw and log-transformed production budgets (`log_budget`), runtime, release month indicators, one-hot encoded genres, and binary flags for the top 15 production studios (pruning rare indicators appearing in fewer than 10 films to reduce overfitting).
* **Data Splitting:** Partitioned into **70% Train (`n = 430`)**, **15% Test (`n = 92`)**, and **15% Holdout (`n = 93`)** sets, with `StandardScaler` fit strictly on the training set to prevent data leakage.

---

## Model Benchmarking & Results

### Test Set Comparison (`n = 92`)

| Model | Role | Accuracy | Precision (Hit) | Recall (Hit) | F1-Score (Hit) | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **OneR** | Rule-Based Baseline | 0.478 | 0.407 | 0.256 | 0.314 | 0.465 |
| **Logistic Regression (Tuned, `C=0.1`)** | Linear (L2 Regularized) | **0.684** | 0.659 | **0.674** | **0.667** | 0.699 |
| **Random Forest (Tuned)** | Bagging Ensemble | 0.652 | **0.677** | 0.488 | 0.567 | **0.740** |
| **XGBoost (Tuned)** | Gradient Boosted Trees | 0.641 | 0.619 | 0.605 | 0.612 | 0.674 |

### Final Holdout Validation (`n = 93`)

| Evaluation Split | Sample Size | Accuracy | Precision (Hit) | Recall (Hit) | F1-Score (Hit) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Test Set (Model Selection)** | 92 | 0.684 | 0.659 | 0.674 | 0.667 | 0.699 |
| **Final Holdout Set (Unseen)** | 93 | 0.624 | 0.625 | 0.465 | 0.533 | 0.622 |

---

## Key Findings & Practical Scope

* **Regularized Linear Models vs. Tree Ensembles:** On a 430-row training set with 46 mostly binary features, L2-regularized Logistic Regression (`C=0.1`) achieved the highest F1-score (`0.667`) by combining signals across all features simultaneously, whereas tree-based models split the sparse binary data too thinly.
* **Budget & Studio Dynamics:** Standardized coefficients indicate a U-shaped return pattern—both low-budget productions (e.g., Blumhouse Productions) and major franchise releases (e.g., Universal Pictures, Marvel Studios) hit the 2.5x threshold more consistently than mid-budget films, while March releases (`month_3`) carried the strongest negative weight.
* **Deployment Takeaway:** Because public pre-release datasets omit global marketing spend (P&A), cast and director track records, and post-2020 streaming revenue, this model should be used only as a cautious secondary check during early budget planning rather than a standalone greenlighting tool.

---

## Repository Contents

* `box_office_prediction.ipynb` - Complete Jupyter Notebook containing raw EDA, data cleaning, feature engineering, model tuning, and evaluation.
* `filtered_movies.csv` - Cleaned 615-row dataset used for feature engineering and model training.
* `requirements.txt` - Python package dependencies required to reproduce the analysis.
* `.gitignore` - Excludes the full 1.37M-row raw dataset (`>100 MB`) from version control.

---

## Setup & Reproduction

1. Clone this repository and install dependencies:

```bash
pip install -r requirements.txt
```

2. **Dataset Source & Reproduction:**
   * **Raw Dataset:** The full 1.37M-row raw dataset is sourced from the [Full TMDB Movies Dataset on Kaggle](https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies). Due to GitHub's 100 MB file-size limit, the raw file is excluded from version control via `.gitignore`, though all raw exploratory charts and summary tables remain saved in the executed cells of `box_office_prediction.ipynb`.
   * **Quick Reproduction:** To run the feature engineering and modeling pipeline (`Sections 4–6`) immediately without downloading the full Kaggle archive, load the included `filtered_movies.csv` (`n = 615`) directly into `filtered_df`.
