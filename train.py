import os, json, warnings
import numpy as np
import pandas as pd
import joblib
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing   import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble         import RandomForestClassifier
from sklearn.linear_model     import LogisticRegression
from imblearn.over_sampling   import SMOTE
from xgboost                  import XGBClassifier
from sklearn.metrics          import (roc_auc_score, accuracy_score,
                                      classification_report, confusion_matrix,precision_score, recall_score, f1_score)

# ── paths ──────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
DATA   = os.path.join(BASE, "data", "water_potability.csv")
MDIR   = os.path.join(BASE, "model")
ODIR   = os.path.join(BASE, "outputs")
os.makedirs(MDIR, exist_ok=True)
os.makedirs(ODIR, exist_ok=True)

# ── feature engineering ────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ph_safe"]          = df["ph"].between(6.5, 8.5).astype(int)
    df["hardness_per_tds"] = df["Hardness"] / (df["Solids"] + 1)
    df["thm_sulfate_ratio"]= df["Trihalomethanes"] / (df["Sulfate"] + 1)
    df["log_solids"]       = np.log1p(df["Solids"])
    df["chloramine_x_ph"]  = df["Chloramines"] * df["ph"]
    return df

# ══════════════════════════════════════════════════════════════════════════
def train():
    print("\n" + "═"*56)
    print("  AquaSense — Training Pipeline")
    print("═"*56)

    # 1. Load ─────────────────────────────────────────────────────────────
    df = pd.read_csv(DATA)
    print(f"  Loaded: {df.shape[0]} rows, {df.shape[1]} cols")
    print(f"  Class balance:\n{df['Potability'].value_counts().to_string()}")

    # 2. Feature engineering ──────────────────────────────────────────────
    df = engineer_features(df)

    features = [c for c in df.columns if c != "Potability"]
    X, y = df[features].values, df["Potability"].values

    # 3. Impute ───────────────────────────────────────────────────────────
    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(X)

    # 4. Split ────────────────────────────────────────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # 5. SMOTE ────────────────────────────────────────────────────────────
    sm = SMOTE(random_state=42, k_neighbors=5)
    X_tr, y_tr = sm.fit_resample(X_tr, y_tr)
    print(f"  After SMOTE: {X_tr.shape[0]} training samples")

    # 6. Scale ────────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(X_tr)
    X_te   = scaler.transform(X_te)

    # 7. Models ───────────────────────────────────────────────────────────
    models = {
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.04, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
            scale_pos_weight=1.5, reg_alpha=0.1, reg_lambda=1.5,
            random_state=42, verbosity=0, use_label_encoder=False,
            eval_metric="logloss"
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_split=5,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "LogisticRegression": LogisticRegression(
            C=0.5, max_iter=1000, class_weight="balanced",
            solver="lbfgs", random_state=42
        ),
    }

    results = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n  ── Model Results ──")
    for name, clf in models.items():
        clf.fit(X_tr, y_tr)

        y_prob = clf.predict_proba(X_te)[:, 1]
        y_pred = clf.predict(X_te)

        auc   = roc_auc_score(y_te, y_prob)
        acc   = accuracy_score(y_te, y_pred)
        cv_sc = cross_val_score(clf, X_tr, y_tr, cv=cv,
                                scoring="roc_auc").mean()
        cm    = confusion_matrix(y_te, y_pred)
        tn, fp, fn, tp = cm.ravel()
        precision = precision_score(y_te, y_pred)
        recall    = recall_score(y_te, y_pred)
        f1        = f1_score(y_te, y_pred)

        print(f"\n  {name}")
        print(f"    AUC  : {auc:.4f}  |  CV-AUC: {cv_sc:.4f}")
        print(f"    Acc  : {acc:.4f}")
        print(f"    TP={tp} FP={fp} TN={tn} FN={fn}")

        results.append({
                "model": name,
                "auc": auc,
                "cv_auc": cv_sc,
                "accuracy": acc,
                "precision": precision_score(y_te, y_pred),
                "recall": recall_score(y_te, y_pred),
                "f1_score": f1_score(y_te, y_pred),
                "tp": int(tp), "fp": int(fp),
                "tn": int(tn), "fn": int(fn)
            })

    # 8. Save results ─────────────────────────────────────────────────────
    df_res = pd.DataFrame(results).sort_values("auc", ascending=False)
    df_res.to_csv(os.path.join(ODIR, "results.csv"), index=False)
    print(f"\n  Results saved → outputs/results.csv")

    # 9. Save best model ──────────────────────────────────────────────────
    best_name = df_res.iloc[0]["model"]
    best_clf  = models[best_name]
    joblib.dump(best_clf, os.path.join(MDIR, "best_model.pkl"))
    joblib.dump(scaler,   os.path.join(MDIR, "scaler.pkl"))
    joblib.dump(imputer,  os.path.join(MDIR, "imputer.pkl"))

    meta = {"best_model": best_name, "auc": float(df_res.iloc[0]["auc"]),
            "features": features}
    with open(os.path.join(MDIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  Best model : {best_name}  (AUC {df_res.iloc[0]['auc']:.4f})")
    print(f"  Saved      → model/best_model.pkl")
    print("═"*56 + "\n")
    return models, scaler, imputer, features, X_te, y_te, df_res


if __name__ == "__main__":
    train()
