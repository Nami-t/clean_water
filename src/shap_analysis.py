import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

DARK  = "#ffffff"
CARD  = "#ffffff"
BLUE  = "#2563eb"
TEXT  = "#111827"

def _style():
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#d1d5db",
        "axes.labelcolor": "#111827",
        "xtick.color": "#374151",
        "ytick.color": "#374151",
        "text.color": "#111827",
        "grid.color": "#e5e7eb",
        "grid.linewidth": 0.5,
    })


def _get_explainer(model, X_background: np.ndarray):
  
    from sklearn.ensemble import StackingClassifier, RandomForestClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    if isinstance(model, StackingClassifier):
        # Use a small background sample for speed
        bg = shap.sample(X_background, min(100, len(X_background)))
        explainer = shap.KernelExplainer(
            lambda x: model.predict_proba(x)[:, 1], bg
        )
    elif isinstance(model, (XGBClassifier, LGBMClassifier,
                            RandomForestClassifier)):
        explainer = shap.TreeExplainer(model)
    else:
        bg = shap.sample(X_background, min(100, len(X_background)))
        explainer = shap.KernelExplainer(
            lambda x: model.predict_proba(x)[:, 1], bg
        )
    return explainer


def generate_shap(model, X: np.ndarray, feature_names: list,out_dir: str, n_samples: int = 200):
 
    os.makedirs(out_dir, exist_ok=True)
    _style()
    plt.style.use("default")

    print(f"  [SHAP] Computing values on {min(n_samples, len(X))} samples …")

    # Subsample for speed
    idx   = np.random.choice(len(X), min(n_samples, len(X)), replace=False)
    X_sub = X[idx]

    explainer   = _get_explainer(model, X_sub)
    shap_values = explainer(X_sub)

    # Normalise shap_values to a 2-D array if needed
    if hasattr(shap_values, "values"):
        sv = shap_values.values
    else:
        sv = np.array(shap_values)

    if sv.ndim == 3:          # multi-output → class 1
        sv = sv[:, :, 1]

    # ── 1. Summary beeswarm ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor(DARK)
    shap.summary_plot(sv, X_sub, feature_names=feature_names,
                      show=False, plot_size=None, color_bar=True)
    ax = plt.gca()
    ax.set_facecolor(CARD)
    ax.set_title("SHAP Summary — Feature Impact", color=TEXT,
                 fontsize=13, fontweight="bold")
    path = os.path.join(out_dir, "shap_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"  Saved: {path}")

    # ── 2. Bar plot (mean |SHAP|) ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(DARK)
    shap.summary_plot(sv, X_sub, feature_names=feature_names,
                      plot_type="bar", show=False, plot_size=None)
    ax = plt.gca()
    ax.set_facecolor(CARD)
    ax.set_title("SHAP Feature Importance (mean |SHAP|)", color=TEXT,
                 fontsize=13, fontweight="bold")
    path = os.path.join(out_dir, "shap_bar.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"  Saved: {path}")

    # ── 3. Dependence plots — top-2 features ────────────────────────────
    mean_abs = np.abs(sv).mean(axis=0)
    top2_idx = np.argsort(mean_abs)[-2:][::-1]

    for fi in top2_idx:
        fname = feature_names[fi] if fi < len(feature_names) else f"f{fi}"
        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor(DARK)
        shap.dependence_plot(fi, sv, X_sub,
                             feature_names=feature_names,
                             ax=ax, show=False)
        ax.set_facecolor(CARD)
        ax.set_title(f"SHAP Dependence — {fname}", color=TEXT,
                     fontsize=12, fontweight="bold")
        safe_name = fname.replace("/", "_").replace(" ", "_")
        path = os.path.join(out_dir, f"shap_dependence_{safe_name}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
        plt.close()
        print(f"  Saved: {path}")

    # ── 4. Waterfall plot — single sample (index 0) ──────────────────────
    try:
        exp_single = explainer(X_sub[:1])
        if hasattr(exp_single, "values") and exp_single.values.ndim == 3:
            # multi-output: pick class 1
            import copy
            exp_single = copy.copy(exp_single)
            exp_single.values         = exp_single.values[:, :, 1]
            exp_single.base_values    = exp_single.base_values[:, 1]

        fig, ax = plt.subplots(figsize=(9, 5))
        fig.patch.set_facecolor(DARK)
        shap.plots.waterfall(exp_single[0], show=False, max_display=12)
        ax = plt.gca()
        ax.set_facecolor(CARD)
        ax.set_title("SHAP Waterfall — Single Sample", color=TEXT,
                     fontsize=12, fontweight="bold")
        path = os.path.join(out_dir, "shap_waterfall.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
        plt.close()
        print(f"  Saved: {path}")
    except Exception as e:
        print(f"  [SHAP waterfall skipped] {e}")

    print("  [SHAP] All plots saved.")
    return sv
