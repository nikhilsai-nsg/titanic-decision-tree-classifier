# Titanic Survival Prediction — Decision Tree Classifier

**Data Science Internship — Project 4**

A beginner-friendly, well-documented, end-to-end **supervised machine learning** project that predicts passenger survival aboard the RMS *Titanic* using a **Decision Tree Classifier** and **Scikit-Learn Pipelines**.

---

## Project Overview

This project walks step by step through a complete binary classification workflow — from loading and exploring data, to leak-free preprocessing inside a Scikit-Learn `Pipeline`, stratified train/test splitting, model training, evaluation, decision tree visualization, feature importance analysis, overfitting diagnostics, and saving the trained pipeline with `joblib`.

Every notebook section includes plain-English Markdown explanations designed for beginners presenting this work during a Data Science internship.

---

## Objective

Predict the binary target variable **`survived`**:
- `0` = Did not survive
- `1` = Survived

using sensible, non-leaky passenger attributes (`pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`).

---

## Dataset Description & Attribution

- **Source:** Reused directly from Project 1 (`Titanic-EDA-Pandas/data/titanic.csv`), originally sourced from the Seaborn public dataset repository:  
  https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv
- **Local File:** `data/titanic.csv` (offline-ready; identical copy verified by SHA-256 hash)
- **Dimensions:** `891` rows × `15` columns
- **Target Distribution:** `549` Did not survive (`61.62%`) | `342` Survived (`38.38%`)

### Selected Predictive Features (7)

| Feature | Type | Preprocessing (fitted on `X_train` only) |
| :--- | :--- | :--- |
| `pclass` | Numerical (ordered 1/2/3) | Median imputation |
| `age` | Numerical (`177` missing) | Median imputation (`28.50` from training split) |
| `sibsp` | Numerical | Median imputation |
| `parch` | Numerical | Median imputation |
| `fare` | Numerical | Median imputation |
| `sex` | Categorical | Mode imputation + One-Hot Encoding |
| `embarked` | Categorical (`2` missing) | Mode imputation (`'S'`) + One-Hot Encoding |

### Excluded Columns (Leakage / Redundancy Prevention)
- `alive` — **Excluded to prevent target leakage** (exact text copy of `survived`).
- `class`, `embark_town` — Duplicates of `pclass` and `embarked`.
- `who`, `adult_male`, `alone` — Derived/redundant columns.
- `deck` — Dropped due to `77.22%` missing values (`688` of `891` rows).

---

## Machine Learning Workflow

1. **Introduction** — Supervised ML, binary classification, and how Decision Trees work.
2. **Import Libraries** — Reproducible seed (`RANDOM_STATE = 42`) and version checks.
3. **Load Dataset** — Inspect shape, dtypes, and summary statistics from local CSV.
4. **Exploratory Data Analysis** — Survival rate by sex & class, age/fare distributions, missing values.
5. **Data Preparation** — Feature selection, leakage checks, and defining an unfitted `ColumnTransformer`.
6. **Train/Test Split** — Stratified 80/20 split (`712` train / `179` test, `random_state=42`).
7. **Model Training** — `Pipeline([preprocessor, DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)])` fitted only on `X_train`.
8. **Model Prediction** — Class labels and survival probabilities on unseen test passengers.
9. **Model Evaluation** — Accuracy, Confusion Matrix heatmap, Classification Report, and binary MSE (with clear explanation that `MSE == 1 - Accuracy`).
10. **Decision Tree Visualization** — Readable `plot_tree` diagram and `export_text` rule summary.
11. **Feature Importance** — Sorted Gini-reduction bar chart (noting correlation ≠ causation).
12. **Overfitting Check** — Unpruned vs. pruned vs. simpler tree comparison plus 5-fold cross-validation strictly on the training set.
13. **Model Persistence** — Saving and reloading `decision_tree_pipeline.joblib` and predicting on new passenger records.
14. **Conclusion** — Summary, limitations, and key supervised learning takeaways.

---

## Evaluation Metrics (Unseen Test Set, n = 179)

| Metric | Value |
| :--- | :--- |
| **Test Accuracy** | **77.65%** (`139` / `179` correct) |
| **Training Accuracy** | `83.57%` (`Train - Test gap = 5.91%`) |
| **5-Fold CV Accuracy (Train)** | `82.03%` |
| **MSE (binary 0/1)** | `0.2235` *(equals `1 - Accuracy`; regression metric included per internship brief)* |

### Confusion Matrix

| | Predicted: Did not survive (0) | Predicted: Survived (1) |
| :--- | :---: | :---: |
| **Actual: Did not survive (0)** | **101** (TN) | **9** (FP) |
| **Actual: Survived (1)** | **31** (FN) | **38** (TP) |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Did not survive (`0`) | `0.7652` | `0.9182` | `0.8347` | `110` |
| Survived (`1`) | `0.8085` | `0.5507` | `0.6552` | `69` |
| **Macro Avg** | `0.7868` | `0.7345` | `0.7449` | `179` |
| **Weighted Avg** | `0.7819` | `0.7765` | `0.7655` | `179` |

---

## Key Findings

- **Top survival drivers (EDA):** Women survived at `74.2%` vs. men at `18.9%`. First-class passengers survived at `63.0%` vs. `47.3%` in 2nd class and `24.2%` in 3rd class.
- **Most important tree features:** `sex_female` (`59.4%`), `pclass` (`20.6%`), `age` (`10.5%`), `fare` (`5.6%`), `embarked_S` (`3.8%`), and `parch` (`0.1%`). Because `sex_male` is the exact complement of `sex_female`, it receives `0.0%`. *Feature importance does not prove causation.*
- **Overfitting demonstration:** An unpruned tree (`depth=23`, `152` leaves) memorized the training set (`98.31%` train accuracy, `15.63%` train-test gap) while scoring lower on 5-fold training CV (`78.10%`) than our pruned tree (`82.03%`, `depth=4`, `14` leaves). Even though the unpruned tree scored higher (`82.68%`) on this single small 179-row test split, cross-validation confirms pruning generalizes more reliably.

---

## Saved Model & Reusability

The complete fitted preprocessing + Decision Tree pipeline is saved at:

```text
decision_tree_pipeline.joblib   (~7.6 KB)
```

To **regenerate** the model file at any time, simply re-run all cells of `titanic_ml.ipynb` from top to bottom.

Example usage in Python:

```python
import joblib
import pandas as pd

pipeline = joblib.load("decision_tree_pipeline.joblib")
new_passenger = pd.DataFrame([{
    "pclass": 1, "sex": "female", "age": 29.0,
    "sibsp": 0, "parch": 0, "fare": 85.0, "embarked": "C",
}])
print("Prediction:", pipeline.predict(new_passenger)[0])          # 1 = Survived
print("Probability:", pipeline.predict_proba(new_passenger)[0, 1])
```

---

## Installation Instructions

1. Open a terminal inside the project directory:
   ```powershell
   cd C:\xampp\htdocs\Titanic-Decision-Tree-Classifier
   ```

2. Create a local virtual environment (if not already present) and activate it:
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. Install compatible dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## How to Run the Notebook

- **Interactive Jupyter Notebook:**
  ```powershell
  .\.venv\Scripts\python.exe -m jupyter notebook titanic_ml.ipynb
  ```
  Then choose **Kernel → Restart & Run All**.

- **Headless verification / re-execution:**
  ```powershell
  .\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace titanic_ml.ipynb
  ```

---

## Limitations

- **Small sample size:** `891` passengers (`179` test rows) means accuracy fluctuates noticeably across different random splits.
- **Simple imputation:** Missing `age` values (`19.9%`) use a single training-set median rather than class- or title-aware imputation.
- **Single-tree variance:** Individual Decision Trees are less stable than ensemble models like Random Forests or Gradient Boosting.
- **No grid-searched hyperparameter tuning:** Hyperparameters were chosen for simplicity and readability rather than exhaustive cross-validated search.
- **Historical context:** Patterns reflect 1912 evacuation norms on one ship, not causal rules.

---

## Project Structure

```text
Titanic-Decision-Tree-Classifier/
├── data/
│   └── titanic.csv                    # Local copy from Project 1 (891 rows x 15 columns)
├── decision_tree_pipeline.joblib      # Saved preprocessing + Decision Tree pipeline (~7.6 KB)
├── titanic_ml.ipynb                   # Complete executed notebook (code, outputs, charts, explanations)
├── requirements.txt                   # Pinned Python dependencies
├── README.md                          # Project documentation
├── .gitignore                         # Ignores .venv/, caches, and Jupyter checkpoints
└── .venv/                             # Local virtual environment (ignored by Git)
```
