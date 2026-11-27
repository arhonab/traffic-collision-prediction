import os
import pandas as pd
from sklearn.linear_model import Lasso

DATA_PATH = os.path.join("data", "NCDB_2017.csv")

# Exclude P_ISEV and C_SEV from predictors to prevent target leakage
FEATURES = [
    "C_YEAR", "C_MNTH", "C_WDAY", "C_HOUR", "C_VEHS", "C_CONF",
    "C_RCFG", "C_WTHR", "C_RSUR", "C_RALN", "C_TRAF", "V_ID", "V_TYPE",
    "V_YEAR", "P_ID", "P_SEX", "P_AGE", "P_PSN", "P_SAFE", "P_USER",
]


def prepare_dataset(data_path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(data_path, dtype="string")
    raw_count = len(df)

    # Encode P_SEX ('F' -> 1, 'M' -> 2) if stored as letters
    if "P_SEX" in df.columns:
        df["P_SEX"] = df["P_SEX"].replace({"F": "1", "M": "2"})

    # Derive binary Outcome from P_ISEV (3 = Fatality -> 1; 1 or 2 = Non-Fatal -> 0)
    if "Outcome" not in df.columns:
        df["P_ISEV"] = pd.to_numeric(df["P_ISEV"], errors="coerce")
        df = df[df["P_ISEV"].isin([1, 2, 3])].copy()
        df["Outcome"] = (df["P_ISEV"] == 3).astype(int)

    for col in FEATURES + ["Outcome"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df[df[col] < 77770]

    print(f"Loaded {raw_count} rows -> {len(df)} valid rows after filtering.")
    return df


def select_top_features(data_path: str = DATA_PATH, top_k: int = 10) -> list[str]:
    df = prepare_dataset(data_path)
    X = df[FEATURES]
    y = df["Outcome"]

    lasso = Lasso(alpha=0.001, random_state=42)
    lasso.fit(X, y)

    coef_series = pd.Series(lasso.coef_, index=FEATURES)
    ranked = coef_series.reindex(coef_series.abs().sort_values(ascending=False).index)

    print(f"\nTop {top_k} Selected Features:")
    for feat, weight in ranked.head(top_k).items():
        print(f"  {feat:<8} (coef = {weight:.6f})")

    return ranked.head(top_k).index.tolist()


if __name__ == "__main__":
    select_top_features()
