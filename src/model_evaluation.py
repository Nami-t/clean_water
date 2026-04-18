import os
import numpy as np
import pandas as pd
import matplotlib
from sklearn import metrics
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.metrics import (
    roc_auc_score, accuracy_score, classification_report,
    confusion_matrix, roc_curve, precision_recall_curve, average_precision_score, precision_score, recall_score,
    f1_score, 
)

# ── style constants ────────────────────────────────────────────────────────
DARK  = "#ffffff"
CARD  = "#ffffff"
BLUE  = "#2563eb"
GREEN = "#16a34a"
RED   = "#dc2626"
AMBER = "#d97706"
TEXT  = "#111827"
MUTED = "#6b7280"

def _style():
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#d1d5db",
        "axes.labelcolor": "#111827",
        "xtick.color": "#6b7280",
        "ytick.color": "#6b7280",
        "text.color": "#111827",
        "grid.color": "#e5e7eb",
        "grid.linewidth": 0.6,
    })


def evaluate(y_true, y_pred, y_proba):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_proba)
    }
    return metrics


# ── Confusion Matrix ───────────────────────────────────────────────────────
def plot_confusion_matrix(y_test, y_pred, out_dir: str):
    _style()
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor(DARK)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Potable", "Potable"],
                yticklabels=["Not Potable", "Potable"],
                linewidths=1, linecolor="#1e2d42",
                annot_kws={"size": 14, "weight": "bold", "color": TEXT},
                ax=ax)
    ax.set_xlabel("Predicted", labelpad=8)
    ax.set_ylabel("Actual",    labelpad=8)
    ax.set_title("Confusion Matrix", color=TEXT, fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(colors=MUTED, labelsize=9)

    path = os.path.join(out_dir, "confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"  Saved: {path}")


# ── ROC Curve ─────────────────────────────────────────────────────────────
def plot_roc_curve(y_test, y_proba_dict: dict, out_dir: str):
    """
    y_proba_dict: {"ModelName": proba_array, ...}
    Plots multiple models on the same axes for comparison.
    """
    _style()
    colors = [BLUE, GREEN, AMBER, "#a855f7", RED]
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(DARK)

    for (name, proba), color in zip(y_proba_dict.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name}  (AUC {auc:.3f})")

    ax.plot([0, 1], [0, 1], "--", color="#2a3a4a", lw=1.2)
    ax.fill_between([0, 1], [0, 1], alpha=0.04, color=MUTED)

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Model Comparison", color=TEXT,
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=9, framealpha=0.15, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)

    path = os.path.join(out_dir, "roc_curve.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"  Saved: {path}")


# ── Precision-Recall Curve ────────────────────────────────────────────────
def plot_pr_curve(y_test, y_proba_dict: dict, out_dir: str):
    _style()
    colors = [BLUE, GREEN, AMBER, "#a855f7", RED]
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(DARK)

    for (name, proba), color in zip(y_proba_dict.items(), colors):
        prec, rec, _ = precision_recall_curve(y_test, proba)
        ap = average_precision_score(y_test, proba)
        ax.plot(rec, prec, color=color, lw=2, label=f"{name}  (AP {ap:.3f})")

    baseline = y_test.mean()
    ax.axhline(baseline, color=MUTED, lw=1, ls="--",
               label=f"Baseline ({baseline:.2f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve", color=TEXT,
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=9, framealpha=0.15)
    ax.grid(True, alpha=0.3)

    path = os.path.join(out_dir, "pr_curve.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"  Saved: {path}")


# ── Model Comparison Bar Chart ────────────────────────────────────────────
def plot_model_comparison(results_df: pd.DataFrame, out_dir: str):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(DARK)
    fig.suptitle("Model Comparison", color=TEXT, fontsize=14,
                 fontweight="bold", y=1.02)

    metrics = [("auc", "AUC-ROC"), ("accuracy", "Accuracy")]
    bar_colors = [BLUE, GREEN, AMBER, "#a855f7", RED]

    for ax, (col, label) in zip(axes, metrics):
        vals   = results_df[col].values
        names  = results_df["model"].values
        colors = bar_colors[:len(names)]

        bars = ax.barh(names, vals, color=colors, height=0.5,
                       edgecolor="#1e2d42", linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(val - 0.005, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", ha="right",
                    color=DARK, fontsize=9, fontweight="bold")

        ax.set_xlabel(label)
        ax.set_title(label, color=TEXT, fontsize=11)
        ax.set_xlim(0, 1.05)
        ax.grid(True, alpha=0.3, axis="x")
        ax.invert_yaxis()

    plt.tight_layout()
    path = os.path.join(out_dir, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"  Saved: {path}")


# ── Feature Importance (tree-based) ──────────────────────────────────────
def plot_feature_importance(model, feature_names, out_dir):
    import matplotlib.pyplot as plt
    import numpy as np
    import os

    plt.figure(figsize=(10, 6))

    # Tree-based models (RF, XGB, LGBM, CatBoost)
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_

    # Linear models
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])

    else:
        print(" Feature importance not supported for this model.")
        return

    indices = np.argsort(importances)[::-1]

    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)),
               [feature_names[i] for i in indices],
               rotation=90)

    plt.title("Feature Importance")
    plt.tight_layout()

    out = os.path.join(out_dir, "feature_importance.png")
    plt.savefig(out)
    plt.close()

    print(f"  Saved: {out}")
   