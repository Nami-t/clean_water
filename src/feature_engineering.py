import numpy as np
import pandas as pd


def calculate_wqi(row: pd.Series) -> float:
    # pH penalty: 0 at pH 7, grows outward
    ph_score        = abs(7.0 - row["ph"]) / 7.0

    # Turbidity: WHO limit 4 NTU → score > 1 = bad
    turbidity_score = row["Turbidity"] / 4.0

    # TDS: WHO limit 500 mg/L
    solids_score    = row["Solids"] / 500.0

    # Chloramines: WHO limit 4 mg/L
    chloramine_score = row["Chloramines"] / 4.0

    # Trihalomethanes: WHO limit 80 µg/L
    thm_score       = row["Trihalomethanes"] / 80.0

    # Sulfate: WHO limit 250 mg/L
    sulfate_score   = row["Sulfate"] / 250.0

    # Weighted composite (weights sum to 1)
    wqi = (
        0.20 * ph_score +
        0.15 * turbidity_score +
        0.20 * solids_score +
        0.15 * chloramine_score +
        0.15 * thm_score +
        0.15 * sulfate_score
    )
    return round(wqi, 6)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Composite water quality index
    df["WQI"] = df.apply(calculate_wqi, axis=1)

    # 2. pH safety flag (WHO: 6.5–8.5)
    df["ph_safe"] = df["ph"].between(6.5, 8.5).astype(int)

    # 3. Interaction: chloramines × pH (disinfection effectiveness)
    df["chloramine_x_ph"] = df["Chloramines"] * df["ph"]

    # 4. Log-transform right-skewed features
    df["log_Solids"]    = np.log1p(df["Solids"])
    df["log_Turbidity"] = np.log1p(df["Turbidity"])

    # 5. Hardness-to-TDS ratio (mineral balance)
    df["hardness_per_tds"] = df["Hardness"] / (df["Solids"] + 1)

    # 6. THM-to-Sulfate ratio (disinfection by-products vs natural minerals)
    df["thm_sulfate_ratio"] = df["Trihalomethanes"] / (df["Sulfate"] + 1)

    # 7. Conductivity-to-TDS ratio
    df["cond_tds_ratio"] = df["Conductivity"] / (df["Solids"] + 1)

    print(f"[features] Shape after engineering: {df.shape}")
    return df
