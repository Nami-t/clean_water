import joblib
import os

import numpy as np
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble        import RandomForestClassifier, StackingClassifier
from sklearn.linear_model    import LogisticRegression
from xgboost                 import XGBClassifier
from lightgbm                import LGBMClassifier
from catboost                import CatBoostClassifier
from imblearn.over_sampling  import SMOTE


def split_data(X, y, random_state: int = 42):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    sm = SMOTE(random_state=random_state, k_neighbors=5)
    X_train, y_train = sm.fit_resample(X_train, y_train)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)          

    return X_train, X_test, y_train, y_test, scaler   


def build_model() -> StackingClassifier:
    base_models = [
        ("rf", RandomForestClassifier(
            n_estimators=300, max_depth=12,
            min_samples_split=5, class_weight="balanced",
            random_state=42, n_jobs=-1
        )),
        ("xgb", XGBClassifier(
            n_estimators=400, learning_rate=0.03, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=1.5, reg_alpha=0.1, reg_lambda=1.5,
            random_state=42, verbosity=0, eval_metric="logloss"
        )),
        ("lgbm", LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=63,
            class_weight="balanced", random_state=42, verbose=-1
        )),
        ("cat", CatBoostClassifier(
            iterations=400, learning_rate=0.03, depth=6,
            auto_class_weights="Balanced", verbose=0, random_state=42
        )),
    ]

    meta = LogisticRegression(
        class_weight="balanced", C=0.5, max_iter=1000, solver="lbfgs"
    )

    stack = StackingClassifier(
        estimators=base_models,
        final_estimator=meta,
        cv=5,              
        passthrough=True, 
        n_jobs=-1
    )
    return stack
