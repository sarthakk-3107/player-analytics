"""
Notebook 02: Churn Prediction

Run:    python notebooks/02_churn_model.py

Trains a logistic regression baseline and a gradient boosting model to predict
which players will churn within 14 days, using only data from their first 14 days.
"""

# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve

from src.features import build_features, split_features_labels
from src.models import train_and_evaluate, print_summary

sns.set_theme(style="whitegrid", palette="muted")

# %% [markdown]
# ## Load events and build features

# %%
events = pd.read_parquet("data/events.parquet")
events["event_date"] = pd.to_datetime(events["event_date"])
events["signup_date"] = pd.to_datetime(events["signup_date"])

print("Building features (this takes a moment for 10K players)...")
features = build_features(events)
print(f"Feature matrix: {features.shape}")
print(f"Churn rate: {features['churned'].mean():.2%}")
features.head()

# %% [markdown]
# ## Train and evaluate models

# %%
X, y = split_features_labels(features)
print(f"X shape: {X.shape}, y shape: {y.shape}")

results = train_and_evaluate(X, y, random_state=42)
print_summary(results)

# %% [markdown]
# ## ROC and Precision-Recall curves

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# ROC
for name, color in [("logistic_regression", "#7c9c45"), ("gradient_boosting", "#0079b3")]:
    r = results[name]
    fpr, tpr, _ = roc_curve(r["y_test"], r["y_proba"])
    label = f"{name.replace('_', ' ').title()} (AUC={r['roc_auc']:.3f})"
    axes[0].plot(fpr, tpr, lw=2.5, label=label, color=color)
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curves")
axes[0].legend(loc="lower right")

# PR
for name, color in [("logistic_regression", "#7c9c45"), ("gradient_boosting", "#0079b3")]:
    r = results[name]
    prec, rec, _ = precision_recall_curve(r["y_test"], r["y_proba"])
    label = f"{name.replace('_', ' ').title()} (PR-AUC={r['pr_auc']:.3f})"
    axes[1].plot(rec, prec, lw=2.5, label=label, color=color)
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall Curves")
axes[1].legend(loc="lower left")

plt.tight_layout()
plt.savefig("notebooks/fig_model_curves.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Feature importances (Gradient Boosting)

# %%
gb_imps = results["gradient_boosting"]["feature_importances"]
imp_df = (
    pd.Series(gb_imps)
    .sort_values(ascending=True)
    .tail(10)
    .reset_index()
)
imp_df.columns = ["feature", "importance"]

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(imp_df["feature"], imp_df["importance"], color="#0079b3")
ax.set_xlabel("Importance")
ax.set_title("Top 10 Features for Churn Prediction (Gradient Boosting)")
plt.tight_layout()
plt.savefig("notebooks/fig_feature_importance.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## What does the model tell us?
#
# Recency dominates - `days_since_last_active` is the single strongest signal,
# as expected in any retention/churn problem. Total session volume, weekend
# engagement, and archetype follow.
#
# **Caveats:**
# - The model is built on synthetic data with known generating patterns. Real player
#   data is messier and the relative feature ordering would shift.
# - We use a 14-day prediction window. Shorter windows (D7) are easier to predict but
#   give the team less lead time to intervene.
# - We did not handle class imbalance beyond `class_weight='balanced'` in logreg -
#   in production we'd evaluate SMOTE or focal loss.
