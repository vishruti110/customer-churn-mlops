"""
build_notebooks.py
==================
Generates the two project notebooks programmatically with nbformat. We build
them in code (rather than hand-writing JSON) so they are always valid and easy
to regenerate. Run:  python notebooks/build_notebooks.py
"""

from __future__ import annotations

import os

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = os.path.dirname(__file__)


def md(text: str):
    return new_markdown_cell(text)


def code(text: str):
    return new_code_cell(text)


# --------------------------------------------------------------------------- #
# Notebook 1 - Exploratory Data Analysis                                       #
# --------------------------------------------------------------------------- #
def build_eda() -> nbf.NotebookNode:
    cells = [
        md(
            "# 01 - Exploratory Data Analysis (EDA)\n"
            "\n"
            "**Goal:** understand the customer base and find which factors look "
            "associated with churn *before* we model anything. Good EDA is what "
            "separates a thoughtful project from a 'throw data at a model' one.\n"
            "\n"
            "We'll cover: data shape & quality, the target balance, numeric vs "
            "categorical drivers, and a correlation view."
        ),
        code(
            "# We run from the repo root so the `src` package imports cleanly.\n"
            "import sys, os\n"
            "sys.path.append(os.path.abspath('..'))\n"
            "\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "\n"
            "sns.set_theme(style='whitegrid')  # clean default aesthetics\n"
            "pd.set_option('display.max_columns', None)"
        ),
        md(
            "## 1. Load the data\n"
            "We load the real **IBM Telco Customer Churn** dataset via "
            "`src.data.load_raw`, which also cleans the known quirks (blank "
            "`TotalCharges`, `Churn` Yes/No -> 1/0)."
        ),
        code(
            "from src.data import load_raw\n"
            "df = load_raw()\n"
            "print(df.shape)\n"
            "df.head()"
        ),
        md(
            "## 2. Data quality check\n"
            "First thing every analyst does: look for missing values, dtypes, and "
            "obviously broken ranges. Surprises here save hours later."
        ),
        code(
            "# Missing values per column (the loader already cleaned TotalCharges).\n"
            "display(df.isna().sum())\n"
            "\n"
            "# Quick statistical summary of the numeric columns.\n"
            "df.describe()"
        ),
        md(
            "## 3. How balanced is the target?\n"
            "Churn problems are usually *imbalanced*. Knowing the positive rate "
            "tells us (a) accuracy will be a misleading metric and (b) we may want "
            "resampling (we use SMOTE in training)."
        ),
        code(
            "churn_rate = df['churn'].mean()\n"
            "print(f'Churn rate: {churn_rate:.1%}')\n"
            "\n"
            "ax = df['churn'].value_counts().plot(kind='bar', color=['#4C72B0', '#DD8452'])\n"
            "ax.set_xticklabels(['Stay (0)', 'Churn (1)'], rotation=0)\n"
            "ax.set_title('Class balance')\n"
            "plt.show()"
        ),
        md(
            "## 4. Numeric drivers of churn\n"
            "We compare the distribution of each numeric feature for churners vs "
            "non-churners. Clear separation = predictive signal. Watch how short "
            "tenure and more support calls skew toward churn."
        ),
        code(
            "numeric = ['tenure', 'MonthlyCharges', 'TotalCharges']\n"
            "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n"
            "for ax, col in zip(axes.ravel(), numeric):\n"
            "    # Overlaid histograms split by the churn label.\n"
            "    sns.histplot(data=df, x=col, hue='churn', bins=30,\n"
            "                 element='step', stat='density', common_norm=False, ax=ax)\n"
            "    ax.set_title(f'{col} by churn')\n"
            "fig.tight_layout()\n"
            "plt.show()"
        ),
        md(
            "## 5. Categorical drivers of churn\n"
            "For each category we plot the *churn rate within each level*. This is "
            "far more informative than raw counts - it directly answers 'which "
            "groups leave most?'. Expect month-to-month contracts to stand out."
        ),
        code(
            "categorical = ['Contract', 'InternetService', 'PaymentMethod', 'TechSupport']\n"
            "fig, axes = plt.subplots(2, 2, figsize=(13, 9))\n"
            "for ax, col in zip(axes.ravel(), categorical):\n"
            "    # groupby + mean of a 0/1 target = the churn rate per category level.\n"
            "    rates = df.groupby(col)['churn'].mean().sort_values()\n"
            "    rates.plot(kind='barh', ax=ax, color='#4C72B0')\n"
            "    ax.set_title(f'Churn rate by {col}')\n"
            "    ax.set_xlabel('Churn rate')\n"
            "fig.tight_layout()\n"
            "plt.show()"
        ),
        md(
            "## 6. Correlation heatmap (numeric)\n"
            "A quick look at linear relationships. `total_charges` will correlate "
            "with tenure (it's roughly tenure x monthly bill) - a reminder that "
            "some features are partly redundant."
        ),
        code(
            "corr = df[numeric + ['churn']].corr()\n"
            "plt.figure(figsize=(6, 5))\n"
            "sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)\n"
            "plt.title('Numeric correlation matrix')\n"
            "plt.show()"
        ),
        md(
            "## Takeaways\n"
            "- The target is imbalanced (~26.5% churn) -> optimise ROC-AUC, use SMOTE.\n"
            "- **Contract type** and **tenure** are the strongest signals.\n"
            "- Lacking **OnlineSecurity / TechSupport** and using **fibre optic** "
            "or **electronic check** all raise churn.\n"
            "- `TotalCharges` is partly redundant with tenure x MonthlyCharges.\n"
            "\n"
            "Next: **02_modeling.ipynb** turns these insights into a trained, "
            "evaluated, and explained model."
        ),
    ]
    nb = new_notebook(cells=cells)
    nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


# --------------------------------------------------------------------------- #
# Notebook 2 - Modeling, evaluation, explainability                           #
# --------------------------------------------------------------------------- #
def build_modeling() -> nbf.NotebookNode:
    cells = [
        md(
            "# 02 - Modeling, Evaluation & Explainability\n"
            "\n"
            "We reuse the **exact same** pipeline code that powers training and the "
            "API (from `src/`), so this notebook is a transparent window into the "
            "production path - not a throwaway experiment. Steps:\n"
            "1. Stratified split\n"
            "2. Build a leakage-free preprocessing + SMOTE + model pipeline\n"
            "3. Benchmark model families with cross-validation\n"
            "4. Evaluate on the held-out test set (AUC, confusion matrix, ROC/PR)\n"
            "5. Explain the model with permutation importance"
        ),
        code(
            "import sys, os\n"
            "sys.path.append(os.path.abspath('..'))\n"
            "\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "from sklearn.metrics import (roc_auc_score, RocCurveDisplay,\n"
            "                             ConfusionMatrixDisplay, classification_report)\n"
            "\n"
            "from src.data import get_train_test\n"
            "from src.features import build_preprocessor\n"
            "from src.train import _make_pipeline, benchmark_models"
        ),
        md(
            "## 1. Stratified train/test split\n"
            "`stratify=y` (inside `get_train_test`) keeps the churn rate identical "
            "in both splits so our test metrics are trustworthy."
        ),
        code(
            "X_train, X_test, y_train, y_test = get_train_test()\n"
            "print(f'Train: {X_train.shape}  Test: {X_test.shape}')\n"
            "print(f'Train churn rate: {y_train.mean():.1%}  |  Test churn rate: {y_test.mean():.1%}')"
        ),
        md(
            "## 2. Benchmark model families (5-fold CV)\n"
            "We compare logistic regression (linear baseline), random forest, and "
            "XGBoost. Cross-validation gives a robust estimate by averaging over 5 "
            "folds. SMOTE is applied *inside* each fold, so there's no leakage."
        ),
        code(
            "# This is the same function train.py uses. It prints CV ROC-AUC per model.\n"
            "scores = benchmark_models(X_train, y_train)\n"
            "scores"
        ),
        md(
            "## 3. Fit the chosen model\n"
            "XGBoost typically wins on tabular data. For the notebook we fit a "
            "sensible configuration directly (the full `src/train.py` additionally "
            "runs a RandomizedSearchCV to tune hyper-parameters)."
        ),
        code(
            "from xgboost import XGBClassifier\n"
            "pipe = _make_pipeline(XGBClassifier(\n"
            "    n_estimators=400, max_depth=4, learning_rate=0.05,\n"
            "    subsample=0.9, colsample_bytree=0.9,\n"
            "    eval_metric='logloss', random_state=42))\n"
            "pipe.fit(X_train, y_train)"
        ),
        md(
            "## 4. Evaluate on the held-out test set\n"
            "The model has never seen this data. We report ROC-AUC (threshold-free "
            "ranking quality) plus a classification report at the default 0.5 cut."
        ),
        code(
            "proba = pipe.predict_proba(X_test)[:, 1]\n"
            "preds = (proba >= 0.5).astype(int)\n"
            "print(f'Held-out ROC-AUC: {roc_auc_score(y_test, proba):.4f}\\n')\n"
            "print(classification_report(y_test, preds, target_names=['Stay', 'Churn']))"
        ),
        code(
            "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n"
            "ConfusionMatrixDisplay.from_predictions(y_test, preds,\n"
            "    display_labels=['Stay', 'Churn'], cmap='Blues', ax=axes[0])\n"
            "axes[0].set_title('Confusion Matrix')\n"
            "RocCurveDisplay.from_predictions(y_test, proba, ax=axes[1])\n"
            "axes[1].plot([0, 1], [0, 1], '--', color='grey')\n"
            "axes[1].set_title('ROC Curve')\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "## 5. Why does the model decide what it decides?\n"
            "Permutation importance shuffles one feature at a time and measures the "
            "drop in AUC. It's model-agnostic and reflects performance on unseen "
            "data. We expect contract type, tenure, and support calls on top - "
            "matching what we saw in EDA."
        ),
        code(
            "from sklearn.inspection import permutation_importance\n"
            "result = permutation_importance(pipe, X_test, y_test, scoring='roc_auc',\n"
            "                                n_repeats=10, random_state=42, n_jobs=-1)\n"
            "order = np.argsort(result.importances_mean)\n"
            "plt.figure(figsize=(7, 5))\n"
            "plt.barh(np.array(X_test.columns)[order], result.importances_mean[order],\n"
            "         xerr=result.importances_std[order], color='#4C72B0')\n"
            "plt.xlabel('Drop in ROC-AUC when shuffled')\n"
            "plt.title('Permutation Feature Importance')\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "## Conclusion\n"
            "We built a leakage-free, cross-validated, explainable churn model that "
            "scores well on held-out data. The full training script "
            "(`python -m src.train`) adds hyper-parameter tuning and saves the "
            "pipeline; `api/app.py` then serves it over HTTP.\n"
            "\n"
            "**Business read:** the biggest lever is moving customers off "
            "month-to-month contracts and reducing support friction early in the "
            "customer lifecycle."
        ),
    ]
    nb = new_notebook(cells=cells)
    nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def main() -> None:
    nbf.write(build_eda(), os.path.join(HERE, "01_eda.ipynb"))
    nbf.write(build_modeling(), os.path.join(HERE, "02_modeling.ipynb"))
    print("Wrote 01_eda.ipynb and 02_modeling.ipynb")


if __name__ == "__main__":
    main()
