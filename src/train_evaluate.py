import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

DATA_PATH = os.path.join("data", "NCDB_2017.csv")
RESULTS_DIR = "results"

SELECTED_FEATURES = [
    "C_RALN", "V_TYPE", "P_USER", "V_YEAR", "C_TRAF",
    "V_ID", "C_HOUR", "P_AGE", "P_PSN", "C_WDAY",
]


def load_and_clean_data(data_path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(data_path, dtype="string")
    raw_count = len(df)

    if "P_SEX" in df.columns:
        df["P_SEX"] = df["P_SEX"].replace({"F": "1", "M": "2"})

    if "Outcome" not in df.columns:
        df["P_ISEV"] = pd.to_numeric(df["P_ISEV"], errors="coerce")
        df = df[df["P_ISEV"].isin([1, 2, 3])].copy()
        df["Outcome"] = (df["P_ISEV"] == 3).astype(int)

    for col in SELECTED_FEATURES + ["Outcome"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df[df[col] < 77770]

    df["Outcome"] = df["Outcome"].astype(int)
    print(f"Loaded {raw_count} rows -> {len(df)} valid rows.")
    return df


def train_and_visualize(df: pd.DataFrame) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    X = df[SELECTED_FEATURES]
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    preds = model.predict(X_test_scaled)
    probs = model.predict_proba(X_test_scaled)[:, 1]
    auc = roc_auc_score(y_test, probs)

    print(f"\nBalanced Logistic Regression ROC-AUC: {auc:.3f}")
    print(classification_report(y_test, preds, target_names=["Non-Fatal", "Fatal"], zero_division=0))

    # 1. Plot standardized feature coefficients
    coefs = pd.Series(model.coef_[0], index=SELECTED_FEATURES).sort_values()
    plt.figure(figsize=(7, 4.5))
    colors = ["royalblue" if c < 0 else "crimson" for c in coefs]
    coefs.plot(kind="barh", color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Standardized Log-Odds Coefficient")
    plt.title("Top Collision Predictors (Balanced Logistic Regression)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"), dpi=150)
    plt.close()

    # 2. Plot normalized confusion matrix
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, preds, display_labels=["Non-Fatal", "Fatal"], normalize="true", cmap="Blues", ax=ax
    )
    ax.set_title(f"Normalized Confusion Matrix (ROC-AUC = {auc:.2f})")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"Saved feature_importance.png and confusion_matrix.png to {RESULTS_DIR}/")


def plot_pairwise_risk_heatmap(df: pd.DataFrame, col1: str = "C_RALN", col2: str = "C_TRAF") -> None:
    """Plot empirical fatality rate (%) across pairs of discrete collision variables."""
    pivot = df.pivot_table(index=col2, columns=col1, values="Outcome", aggfunc="mean") * 100

    plt.figure(figsize=(7, 5))
    im = plt.imshow(pivot, cmap="YlOrRd", aspect="auto", origin="lower")
    plt.colorbar(im, label="Fatal Collision Rate (%)")
    plt.xticks(range(len(pivot.columns)), pivot.columns)
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xlabel(col1)
    plt.ylabel(col2)
    plt.title(f"Fatality Rate (%) by {col1} and {col2}")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"risk_heatmap_{col1}_{col2}.png"), dpi=150)
    plt.close()
    print(f"Saved risk_heatmap_{col1}_{col2}.png to {RESULTS_DIR}/")


if __name__ == "__main__":
    cleaned_df = load_and_clean_data()
    train_and_visualize(cleaned_df)
    plot_pairwise_risk_heatmap(cleaned_df, "C_RALN", "C_TRAF")
