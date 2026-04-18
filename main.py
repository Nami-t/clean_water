import os, json
import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score

from src.data_preprocessing  import load_data, clean_data
from src.feature_engineering import add_features
from src.model_training      import split_data, build_model
from src.model_evaluation    import evaluate

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "water_potability.csv")
MDIR = os.path.join(BASE, "model")
ODIR = os.path.join(BASE, "outputs")
os.makedirs(MDIR, exist_ok=True)
os.makedirs(ODIR, exist_ok=True)


def main():
    print("\n" + "═"*54)
    print("  AquaSense — Training Pipeline")
    print("═"*54)

    # 1. Load & clean
    df = load_data(DATA)
    df = clean_data(df)

    # 2. Feature engineering
    df = add_features(df)
    feature_names = [c for c in df.columns if c != "Potability"]

    X = df[feature_names].values
    y = df["Potability"].values

    # 3. Split → SMOTE → scale  (all inside split_data — no double SMOTE)
    X_train, X_test, y_train, y_test, scaler = split_data(X, y)
    print(f"\n  Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

    # 4. Build & train stacking ensemble
    print("\n  Training stacking ensemble (RF + XGB + LGBM + CatBoost)…")
    model = build_model()
    model.fit(X_train, y_train)
    print("  Training complete.")

    # 5. Evaluate
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, y_pred, y_proba)

    # 6. Save results CSV
    results = pd.DataFrame([metrics])
    results.to_csv(os.path.join(ODIR, "results.csv"), index=False)

    # 7. Save model artefacts
    joblib.dump(model,  os.path.join(MDIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(MDIR, "scaler.pkl"))

    meta = {"best_model": "StackingClassifier",
            "auc": metrics["auc"],
            "features": feature_names}
    with open(os.path.join(MDIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  Model saved → model/best_model.pkl")
    print(f"  AUC  : {metrics['auc']:.4f}")
    print(f"  Acc  : {metrics['accuracy']:.4f}")
    print("\n  Run  `python visualize.py`  for all graphs & SHAP plots.")
    print("═"*54 + "\n")


if __name__ == "__main__":
    main()
