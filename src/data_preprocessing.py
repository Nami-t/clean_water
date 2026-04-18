import pandas as pd
from sklearn.impute import SimpleImputer


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[load]  {df.shape[0]} rows · {df.shape[1]} cols")
    print(f"[load]  Missing values:\n{df.isnull().sum().to_string()}\n")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Use median imputation per class instead of global mean —
    avoids leaking the overall distribution into minority-class rows.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    feature_cols = [c for c in numeric_cols if c != "Potability"]

    # median imputation grouped by target label
    for col in feature_cols:
        for label in df["Potability"].unique():
            mask = (df["Potability"] == label) & df[col].isna()
            median_val = df.loc[df["Potability"] == label, col].median()
            df.loc[mask, col] = median_val

    # fallback: any remaining NaN (e.g. cols with all-NaN in one class)
    imputer = SimpleImputer(strategy="median")
    df[feature_cols] = imputer.fit_transform(df[feature_cols])

    print(f"[clean] Missing after imputation: {df.isnull().sum().sum()}")
    return df
