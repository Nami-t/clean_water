import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")

from src.data_preprocessing import load_data

BASE  = os.path.dirname(os.path.abspath(__file__))
DATA  = os.path.join(BASE, "data", "water_potability.csv")
ODIR  = os.path.join(BASE, "outputs")
os.makedirs(ODIR, exist_ok=True)

DARK  = "#ffffff"; CARD = "#f8fafc"; BLUE = "#3a7bd5"
GREEN = "#22c55e"; RED  = "#ef4444"; AMBER = "#f59e0b"
TEXT  = "#1e293b"; MUTED= "#64748b"

def style():
    plt.rcParams.update({
        "figure.facecolor": DARK, "axes.facecolor": CARD,
        "axes.edgecolor": "#cbd5e1", "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": TEXT, "grid.color": "#e2e8f0", "grid.linewidth": 0.5,
    })


# ── 1. Distributions ──────────────────────────────────────────────────────
def plot_distributions(df):
    style()
    feats = [c for c in df.columns if c != "Potability"]
    cols  = 3
    rows  = -(-len(feats) // cols)       # ceil division
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3.5))
    fig.patch.set_facecolor(DARK)
    fig.suptitle("Feature Distributions — Potable vs Non-Potable",
                 color=TEXT, fontsize=14, fontweight="bold", y=1.01)

    safe   = df[df["Potability"] == 1]
    unsafe = df[df["Potability"] == 0]

    for i, feat in enumerate(feats):
        ax = axes[i // cols][i % cols]
        ax.hist(unsafe[feat].dropna(), bins=40, alpha=0.6,
                color=RED,   label="Not Potable", density=True)
        ax.hist(safe[feat].dropna(),   bins=40, alpha=0.6,
                color=GREEN, label="Potable",     density=True)
        ax.set_title(feat, color=TEXT, fontsize=10)
        ax.set_xlabel("Value", fontsize=8)
        ax.set_ylabel("Density", fontsize=8)
        ax.legend(fontsize=7, framealpha=0.15)
        ax.grid(True, alpha=0.25)

    for i in range(len(feats), rows * cols):
        axes[i // cols][i % cols].set_visible(False)

    plt.tight_layout()
    out = os.path.join(ODIR, "eda_distributions.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(); print(f"  Saved: {out}")


# ── 2. Correlation Heatmap ────────────────────────────────────────────────
def plot_correlation(df):
    style()
    fig, ax = plt.subplots(figsize=(12, 9))
    fig.patch.set_facecolor(DARK)
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0,
                annot=True, fmt=".2f",
                annot_kws={"size": 8, "color": TEXT},
                linewidths=0.5, linecolor="#cbd5e1",
                ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix", color=TEXT,
                 fontsize=14, fontweight="bold", pad=14)
    ax.tick_params(colors=MUTED, labelsize=8)
    plt.tight_layout()
    out = os.path.join(ODIR, "eda_correlation.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(); print(f"  Saved: {out}")


# ── 3. Class Balance ──────────────────────────────────────────────────────
def plot_class_balance(df):
    style()
    counts = df["Potability"].value_counts().sort_index()
    labels = ["Not Potable", "Potable"]
    clrs   = [RED, GREEN]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    fig.patch.set_facecolor(DARK)
    fig.suptitle("Class Balance", color=TEXT, fontsize=13, fontweight="bold")

    # bar
    bars = ax1.bar(labels, counts.values, color=clrs,
                   edgecolor="#cbd5e1", linewidth=0.8, width=0.5)
    for bar, val in zip(bars, counts.values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                 f"{val}", ha="center", va="bottom", color=TEXT, fontsize=11,
                 fontweight="bold")
    ax1.set_ylabel("Count"); ax1.set_title("Count", color=TEXT)
    ax1.grid(True, alpha=0.25, axis="y")

    # pie
    wedge_props = {"edgecolor": DARK, "linewidth": 2}
    ax2.pie(counts.values, labels=labels, colors=clrs,
            autopct="%1.1f%%", textprops={"color": TEXT},
            wedgeprops=wedge_props, startangle=140)
    ax2.set_title("Proportion", color=TEXT)

    plt.tight_layout()
    out = os.path.join(ODIR, "eda_class_balance.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(); print(f"  Saved: {out}")


# ── 4. Boxplots ───────────────────────────────────────────────────────────
def plot_boxplots(df):
    style()
    feats = [c for c in df.columns if c != "Potability"]
    cols  = 3
    rows  = -(-len(feats) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3.2))
    fig.patch.set_facecolor(DARK)
    fig.suptitle("Boxplots by Potability", color=TEXT,
                 fontsize=14, fontweight="bold", y=1.01)

    for i, feat in enumerate(feats):
        ax = axes[i // cols][i % cols]
        data_plot = [
            df.loc[df["Potability"] == 0, feat].dropna().values,
            df.loc[df["Potability"] == 1, feat].dropna().values,
        ]
        bp = ax.boxplot(data_plot, patch_artist=True,
                        medianprops={"color": TEXT, "linewidth": 2},
                        whiskerprops={"color": MUTED},
                        capprops={"color": MUTED},
                        flierprops={"marker": "o", "markersize": 2,
                                    "markerfacecolor": MUTED, "alpha": 0.4})
        for patch, color in zip(bp["boxes"], [RED, GREEN]):
            patch.set_facecolor(color); patch.set_alpha(0.6)

        ax.set_title(feat, color=TEXT, fontsize=9)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Not\nPotable", "Potable"], fontsize=8)
        ax.grid(True, alpha=0.2, axis="y")

    for i in range(len(feats), rows * cols):
        axes[i // cols][i % cols].set_visible(False)

    plt.tight_layout()
    out = os.path.join(ODIR, "eda_boxplots.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(); print(f"  Saved: {out}")


# ── 5. Missing value heatmap ──────────────────────────────────────────────
def plot_missing(df):
    style()
    miss = df.isnull().mean() * 100
    miss = miss[miss > 0].sort_values(ascending=False)
    if miss.empty:
        print("  No missing values — skipping missing-value plot.")
        return

    fig, ax = plt.subplots(figsize=(8, max(3, len(miss) * 0.5)))
    fig.patch.set_facecolor(DARK)
    bars = ax.barh(miss.index, miss.values,
                   color=AMBER, edgecolor="#cbd5e1", linewidth=0.6)
    for bar, val in zip(bars, miss.values):
        ax.text(val + 0.3, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", color=TEXT, fontsize=9)
    ax.set_xlabel("Missing %")
    ax.set_title("Missing Values per Feature", color=TEXT,
                 fontsize=12, fontweight="bold")
    ax.set_xlim(0, miss.max() + 8)
    ax.grid(True, alpha=0.25, axis="x")
    ax.invert_yaxis()
    plt.tight_layout()
    out = os.path.join(ODIR, "eda_missing.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(); print(f"  Saved: {out}")


# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "═"*52)
    print("  AquaSense — EDA")
    print("═"*52)
    df = load_data(DATA)
    print(f"\n  Dataset summary:\n{df.describe().to_string()}\n")

    plot_distributions(df)
    plot_correlation(df)
    plot_class_balance(df)
    plot_boxplots(df)
    plot_missing(df)

    print("\n  EDA complete. All plots → outputs/")
    print("═"*52 + "\n")