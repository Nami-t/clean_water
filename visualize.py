import os, json, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")

from src.data_preprocessing  import load_data, clean_data
from src.feature_engineering import add_features
from src.model_training      import split_data
from src.model_evaluation    import (plot_confusion_matrix, plot_roc_curve,
                                     plot_pr_curve, plot_model_comparison,
                                     plot_feature_importance)
from src.shap_analysis       import generate_shap
from train import engineer_features

BASE  = os.path.dirname(os.path.abspath(__file__))
DATA  = os.path.join(BASE, "data", "water_potability.csv")
MDIR  = os.path.join(BASE, "model")
ODIR  = os.path.join(BASE, "outputs")
os.makedirs(ODIR, exist_ok=True)

DARK  = "#ffffff"; CARD = "#ffffff"; BLUE = "#2563eb"
GREEN = "#16a34a"; RED  = "#dc2626"; AMBER = "#d97706"
TEXT  = "#111827"; MUTED= "#6b7280"


def style():
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#d1d5db",
        "axes.labelcolor": "#111827",
        "xtick.color": "#6b7280",
        "ytick.color": "#6b7280",
        "text.color": "#111827",
        "grid.color": "#e5e7eb",
        "grid.linewidth": 0.5,
    })

def main():
    print("\n" + "═"*54)
    print("  AquaSense — Visualisations")
    print("═"*54)

    # ── Load model artefacts ─────────────────────────────────────────────
    model   = joblib.load(os.path.join(MDIR, "best_model.pkl"))
    scaler  = joblib.load(os.path.join(MDIR, "scaler.pkl"))
    results = pd.read_csv(os.path.join(ODIR, "results.csv"))

    with open(os.path.join(MDIR, "meta.json")) as f:
        meta = json.load(f)
    feature_names = meta["features"]

    # ── Re-prepare test data ─────────────────────────────────────────────
    df = load_data(DATA)
    df = clean_data(df)
    df = engineer_features(df) 
    X  = df[feature_names].values
    y  = df["Potability"].values

    _, X_test, _, y_test, _ = split_data(X, y)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # ── Standard eval plots ──────────────────────────────────────────────
    print("\n  ── Confusion Matrix")
    plot_confusion_matrix(y_test, y_pred, ODIR)

    print("  ── ROC Curve")
    plot_roc_curve(y_test, {"Stacking": y_proba}, ODIR)

    print("  ── Precision-Recall Curve")
    plot_pr_curve(y_test, {"Stacking": y_proba}, ODIR)

    print("  ── Model Comparison")
    plot_model_comparison(results, ODIR)

    print("  ── Feature Importance")
    plot_feature_importance(model, feature_names, ODIR)

    # ── SHAP ─────────────────────────────────────────────────────────────
    print("\n  ── SHAP Analysis")
    generate_shap(model, X_test, feature_names, ODIR, n_samples=150)

    # ── Prediction distribution ──────────────────────────────────────────
    print("  ── Probability Distribution")
    _plot_prob_distribution(y_test, y_proba)

    print("\n  All visualisations saved → outputs/")
    print("═"*54 + "\n")


def _plot_prob_distribution(y_test, y_proba):
    style()
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(DARK)

    safe   = y_proba[y_test == 1]
    unsafe = y_proba[y_test == 0]

    ax.hist(unsafe, bins=40, alpha=0.65, color=RED,   density=True,
            label="Not Potable (true)", edgecolor=DARK, linewidth=0.3)
    ax.hist(safe,   bins=40, alpha=0.65, color=GREEN, density=True,
            label="Potable (true)",     edgecolor=DARK, linewidth=0.3)

    ax.axvline(0.5, color=AMBER, lw=1.5, ls="--", label="Decision threshold (0.5)")
    ax.set_xlabel("Predicted probability (class = Potable)", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title("Prediction Probability Distribution", color=TEXT,
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.15)
    ax.grid(True, alpha=0.25)

    out = os.path.join(ODIR, "prob_distribution.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(); print(f"  Saved: {out}")


if __name__ == "__main__":
    main()
