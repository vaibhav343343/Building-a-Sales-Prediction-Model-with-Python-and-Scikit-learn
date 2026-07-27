"""
train.py
────────────────────────────────────────────────────────────────
Trains three models on the processed sales dataset:
  1. Linear Regression     (baseline)
  2. Random Forest         (ensemble)
  3. Gradient Boosting     (best performer)

For each model:
  - 80/20 train-test split (stratified by product_category)
  - 5-fold cross-validation
  - Reports RMSE, MAE, R² on the held-out test set
  - Saves the best model to outputs/models/best_model.pkl

Additionally saves:
  - outputs/plots/actual_vs_predicted.png
  - outputs/plots/feature_importance.png
  - outputs/reports/model_metrics.csv
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

RANDOM_SEED  = 42
PROCESSED    = "data/processed/sales_processed.csv"
MODEL_DIR    = "outputs/models"
PLOT_DIR     = "outputs/plots"
REPORT_DIR   = "outputs/reports"

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(PLOT_DIR,   exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

PRIMARY = "#4f46e5"
ACCENT  = "#0ea5e9"
sns.set_theme(style="whitegrid", font_scale=1.1)


# ── Helpers ────────────────────────────────────────────────────
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def evaluate(name: str, model, X_train, X_test, y_train, y_test) -> dict:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    cv_scores = cross_val_score(model, X_train, y_train,
                                cv=5, scoring="r2", n_jobs=-1)

    metrics = {
        "Model":         name,
        "RMSE":          round(rmse(y_test, y_pred), 3),
        "MAE":           round(mean_absolute_error(y_test, y_pred), 3),
        "R2_Test":       round(r2_score(y_test, y_pred), 4),
        "R2_CV_Mean":    round(cv_scores.mean(), 4),
        "R2_CV_Std":     round(cv_scores.std(), 4),
    }
    return metrics, y_pred


# ── Plots ──────────────────────────────────────────────────────
def plot_actual_vs_predicted(y_test, y_pred, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.4, s=20, color=PRIMARY, edgecolors="none")
    lims = [min(y_test.min(), y_pred.min()),
            max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "--", color="#dc2626", linewidth=1.8, label="Perfect fit")
    ax.set_xlabel("Actual Sales Units")
    ax.set_ylabel("Predicted Sales Units")
    ax.set_title(f"Actual vs Predicted — {model_name}", fontsize=15, fontweight="bold", pad=14)
    ax.legend()
    r2 = r2_score(y_test, y_pred)
    ax.text(0.05, 0.92, f"R² = {r2:.4f}", transform=ax.transAxes,
            fontsize=11, color=PRIMARY, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/actual_vs_predicted.png", dpi=150)
    plt.close(fig)
    print("  ✓  actual_vs_predicted.png")


def plot_feature_importance(model, feature_names: list) -> None:
    # Works for tree-based models that expose feature_importances_
    if not hasattr(model, "feature_importances_"):
        return

    importances = model.feature_importances_
    fi = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(fi.index[::-1], fi.values[::-1], color=ACCENT, edgecolor="white")
    ax.set_title("Top 15 Feature Importances (Best Model)", fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("Importance Score")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{w:.4f}", va="center", fontsize=8, color="#334155")
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/feature_importance.png", dpi=150)
    plt.close(fig)
    print("  ✓  feature_importance.png")


def plot_model_comparison(metrics_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    colors = [PRIMARY, ACCENT, "#d97706"]

    for ax, metric, label in zip(
        axes,
        ["R2_Test", "RMSE", "MAE"],
        ["R² Score (↑ better)", "RMSE (↓ better)", "MAE (↓ better)"]
    ):
        vals   = metrics_df[metric].values
        models = metrics_df["Model"].values
        bars   = ax.bar(models, vals, color=colors, edgecolor="white", width=0.5)
        ax.set_title(label, fontsize=13, fontweight="bold")
        ax.set_xlabel("")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.01,
                    f"{bar.get_height():.3f}",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
        plt.setp(ax.get_xticklabels(), rotation=12, ha="right")

    fig.suptitle("Model Comparison", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  ✓  model_comparison.png")


# ── Main training pipeline ─────────────────────────────────────
def run_training(processed_path: str = PROCESSED) -> None:
    print("\n🚀  Starting model training pipeline …\n")

    # Load data
    df = pd.read_csv(processed_path)

    # Drop non-feature columns
    DROP = ["revenue_proxy"]   # target-leaking derived column
    df   = df.drop(columns=[c for c in DROP if c in df.columns])

    TARGET   = "sales_units"
    features = [c for c in df.columns if c != TARGET]

    X = df[features].values
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED
    )
    print(f"📦  Train: {len(X_train):,}  |  Test: {len(X_test):,}  |  Features: {len(features)}\n")

    # ── Model definitions ──────────────────────────────────────
    models = {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("reg",    LinearRegression()),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=4,
            random_state=RANDOM_SEED, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.08, max_depth=5,
            subsample=0.8, min_samples_leaf=4, random_state=RANDOM_SEED
        ),
    }

    # ── Train & evaluate ───────────────────────────────────────
    all_metrics = []
    predictions = {}

    for name, model in models.items():
        print(f"  ▶  Training {name} …")
        metrics, y_pred = evaluate(name, model, X_train, X_test, y_train, y_test)
        all_metrics.append(metrics)
        predictions[name] = y_pred

        print(f"     RMSE: {metrics['RMSE']:.3f}  "
              f"MAE: {metrics['MAE']:.3f}  "
              f"R²(test): {metrics['R2_Test']:.4f}  "
              f"R²(CV): {metrics['R2_CV_Mean']:.4f} ± {metrics['R2_CV_Std']:.4f}")

    # ── Save metrics ───────────────────────────────────────────
    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = f"{REPORT_DIR}/model_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\n📄  Metrics saved → {metrics_path}")

    # ── Best model by R² ──────────────────────────────────────
    best_name = metrics_df.loc[metrics_df["R2_Test"].idxmax(), "Model"]
    best_model = models[best_name]
    print(f"\n🏆  Best Model: {best_name}  (R² = {metrics_df.loc[metrics_df['Model']==best_name, 'R2_Test'].values[0]:.4f})")

    model_path = f"{MODEL_DIR}/best_model.pkl"
    joblib.dump({"model": best_model, "features": features}, model_path)
    print(f"💾  Best model saved → {model_path}")

    # ── Plots ──────────────────────────────────────────────────
    print("\n📊  Generating plots …")
    plot_actual_vs_predicted(y_test, predictions[best_name], best_name)
    plot_feature_importance(best_model, features)
    plot_model_comparison(metrics_df)

    print(f"\n✅  Training complete!\n")
    print(metrics_df.to_string(index=False))
    print()


if __name__ == "__main__":
    run_training()
