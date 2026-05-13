"""
Churn prediction models.

Two models:
1. Logistic Regression - interpretable baseline
2. Gradient Boosting - typically the strong choice for tabular churn

Evaluation: ROC-AUC, PR-AUC, classification report. Honest holdout split.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    roc_curve,
    precision_recall_curve,
)


def train_and_evaluate(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> dict:
    """Train both models and return a comparison dict."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )

    # Scale for logistic regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model 1: Logistic Regression
    logreg = LogisticRegression(max_iter=1000, random_state=random_state, class_weight="balanced")
    logreg.fit(X_train_scaled, y_train)
    logreg_proba = logreg.predict_proba(X_test_scaled)[:, 1]
    logreg_pred = (logreg_proba >= 0.5).astype(int)

    # Model 2: Gradient Boosting
    gb = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        random_state=random_state,
    )
    gb.fit(X_train, y_train)
    gb_proba = gb.predict_proba(X_test)[:, 1]
    gb_pred = (gb_proba >= 0.5).astype(int)

    results = {
        "logistic_regression": {
            "model": logreg,
            "scaler": scaler,
            "roc_auc": roc_auc_score(y_test, logreg_proba),
            "pr_auc": average_precision_score(y_test, logreg_proba),
            "classification_report": classification_report(y_test, logreg_pred, output_dict=True),
            "y_test": y_test,
            "y_proba": logreg_proba,
            "coefficients": dict(zip(X.columns, logreg.coef_[0])),
        },
        "gradient_boosting": {
            "model": gb,
            "roc_auc": roc_auc_score(y_test, gb_proba),
            "pr_auc": average_precision_score(y_test, gb_proba),
            "classification_report": classification_report(y_test, gb_pred, output_dict=True),
            "y_test": y_test,
            "y_proba": gb_proba,
            "feature_importances": dict(zip(X.columns, gb.feature_importances_)),
        },
        "X_test": X_test,
        "X_train": X_train,
    }
    return results


def print_summary(results: dict):
    """Pretty-print the model comparison."""
    print(f"\n{'='*60}")
    print(f"CHURN MODEL RESULTS")
    print(f"{'='*60}\n")

    for name in ["logistic_regression", "gradient_boosting"]:
        r = results[name]
        print(f"{name.upper().replace('_', ' ')}")
        print(f"  ROC-AUC:  {r['roc_auc']:.4f}")
        print(f"  PR-AUC:   {r['pr_auc']:.4f}")
        rep = r["classification_report"]
        print(f"  Churn class precision/recall/f1: "
              f"{rep['1']['precision']:.3f} / {rep['1']['recall']:.3f} / {rep['1']['f1-score']:.3f}")
        print()

    # Top features from gradient boosting
    gb_imps = results["gradient_boosting"]["feature_importances"]
    top_feats = sorted(gb_imps.items(), key=lambda x: -x[1])[:8]
    print("Top features (Gradient Boosting):")
    for feat, imp in top_feats:
        print(f"  {feat:40s} {imp:.4f}")
