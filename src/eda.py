"""
eda.py
────────────────────────────────────────────────────────────────
Exploratory Data Analysis on the raw sales dataset.
Saves all plots to outputs/plots/

Charts generated:
  1. sales_distribution.png       – histogram + KDE of sales_units
  2. sales_by_category.png        – boxplot per product category
  3. sales_by_region.png          – bar chart per region
  4. correlation_heatmap.png      – Pearson correlation heatmap
  5. price_vs_sales.png           – scatter: base_price vs sales_units
  6. discount_vs_sales.png        – scatter: discount_pct vs sales_units
  7. monthly_trend.png            – avg monthly sales trend
  8. holiday_effect.png           – holiday vs non-holiday comparison
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

PLOT_DIR = "outputs/plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# ── Styling ────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
PALETTE = ["#4f46e5", "#0ea5e9", "#d97706", "#16a34a", "#dc2626"]
PRIMARY  = "#4f46e5"
ACCENT   = "#0ea5e9"


def load(path: str = "data/raw/sales_data.csv") -> pd.DataFrame:
    return pd.read_csv(path)


# ── 1. Sales Distribution ──────────────────────────────────────
def plot_sales_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df["sales_units"], bins=50, kde=True, color=PRIMARY,
                 edgecolor="white", linewidth=0.5, ax=ax)
    ax.set_title("Distribution of Weekly Sales Units", fontsize=16, fontweight="bold", pad=14)
    ax.set_xlabel("Sales Units")
    ax.set_ylabel("Frequency")
    stats_txt = (f"Mean: {df['sales_units'].mean():.1f}  |  "
                 f"Median: {df['sales_units'].median():.1f}  |  "
                 f"Std: {df['sales_units'].std():.1f}")
    ax.text(0.98, 0.95, stats_txt, transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color="grey")
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/sales_distribution.png", dpi=150)
    plt.close(fig)
    print("  ✓  sales_distribution.png")


# ── 2. Sales by Category ───────────────────────────────────────
def plot_sales_by_category(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    order = df.groupby("product_category")["sales_units"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="product_category", y="sales_units", order=order,
                palette=PALETTE, width=0.55, linewidth=1.2, fliersize=3, ax=ax)
    ax.set_title("Sales Units by Product Category", fontsize=16, fontweight="bold", pad=14)
    ax.set_xlabel("Product Category")
    ax.set_ylabel("Sales Units")
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/sales_by_category.png", dpi=150)
    plt.close(fig)
    print("  ✓  sales_by_category.png")


# ── 3. Sales by Region ─────────────────────────────────────────
def plot_sales_by_region(df: pd.DataFrame) -> None:
    region_stats = df.groupby("region")["sales_units"].agg(["mean", "sem"]).reset_index()
    region_stats.columns = ["region", "mean", "sem"]
    region_stats = region_stats.sort_values("mean", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(region_stats["region"], region_stats["mean"],
                  color=ACCENT, edgecolor="white", width=0.55)
    ax.errorbar(region_stats["region"], region_stats["mean"],
                yerr=region_stats["sem"] * 1.96,
                fmt="none", color="#334155", capsize=5, linewidth=1.5)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2, f"{bar.get_height():.0f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Average Sales Units by Region (95% CI)", fontsize=16, fontweight="bold", pad=14)
    ax.set_xlabel("Region")
    ax.set_ylabel("Avg Sales Units")
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/sales_by_region.png", dpi=150)
    plt.close(fig)
    print("  ✓  sales_by_region.png")


# ── 4. Correlation Heatmap ─────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    num_cols = ["base_price", "discount_pct", "competitor_price",
                "customer_traffic", "marketing_spend", "is_holiday_season", "sales_units"]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, linecolor="white",
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/correlation_heatmap.png", dpi=150)
    plt.close(fig)
    print("  ✓  correlation_heatmap.png")


# ── 5. Price vs Sales ──────────────────────────────────────────
def plot_price_vs_sales(df: pd.DataFrame) -> None:
    sample = df.sample(min(1000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(10, 5))
    scatter = ax.scatter(sample["base_price"], sample["sales_units"],
                         c=sample["discount_pct"], cmap="viridis",
                         alpha=0.6, s=30, edgecolors="none")
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Discount %", rotation=270, labelpad=15)
    # Trend line
    z = np.polyfit(sample["base_price"], sample["sales_units"], 1)
    p = np.poly1d(z)
    xs = np.linspace(sample["base_price"].min(), sample["base_price"].max(), 200)
    ax.plot(xs, p(xs), color="#dc2626", linewidth=2, label="Trend")
    ax.legend()
    ax.set_title("Base Price vs Sales Units  (colour = Discount %)", fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("Base Price (USD)")
    ax.set_ylabel("Sales Units")
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/price_vs_sales.png", dpi=150)
    plt.close(fig)
    print("  ✓  price_vs_sales.png")


# ── 6. Discount vs Sales ───────────────────────────────────────
def plot_discount_vs_sales(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    bins = pd.cut(df["discount_pct"], bins=8)
    grp  = df.groupby(bins, observed=True)["sales_units"].mean().reset_index()
    grp["label"] = grp["discount_pct"].astype(str)
    ax.bar(grp["label"], grp["sales_units"], color=PRIMARY, edgecolor="white", width=0.7)
    ax.set_title("Average Sales by Discount Range", fontsize=16, fontweight="bold", pad=14)
    ax.set_xlabel("Discount % Bucket")
    ax.set_ylabel("Avg Sales Units")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/discount_vs_sales.png", dpi=150)
    plt.close(fig)
    print("  ✓  discount_vs_sales.png")


# ── 7. Monthly Trend ───────────────────────────────────────────
def plot_monthly_trend(df: pd.DataFrame) -> None:
    monthly = df.groupby("month")["sales_units"].mean()
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(monthly.index, monthly.values, marker="o",
            color=PRIMARY, linewidth=2.5, markersize=7)
    ax.fill_between(monthly.index, monthly.values,
                    alpha=0.15, color=PRIMARY)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_names)
    ax.set_title("Average Weekly Sales by Month", fontsize=16, fontweight="bold", pad=14)
    ax.set_xlabel("Month")
    ax.set_ylabel("Avg Sales Units")
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/monthly_trend.png", dpi=150)
    plt.close(fig)
    print("  ✓  monthly_trend.png")


# ── 8. Holiday Effect ──────────────────────────────────────────
def plot_holiday_effect(df: pd.DataFrame) -> None:
    grp = df.groupby("is_holiday_season")["sales_units"].agg(["mean", "sem"]).reset_index()
    labels = ["Regular Season", "Holiday Season (Nov–Dec)"]
    colors = [ACCENT, "#d97706"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, grp["mean"], color=colors, edgecolor="white", width=0.45)
    ax.errorbar(labels, grp["mean"], yerr=grp["sem"] * 1.96,
                fmt="none", color="#1e293b", capsize=6, linewidth=1.5)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1, f"{bar.get_height():.1f}",
                ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_title("Holiday vs Regular Season Sales", fontsize=16, fontweight="bold", pad=14)
    ax.set_ylabel("Avg Sales Units")
    fig.tight_layout()
    fig.savefig(f"{PLOT_DIR}/holiday_effect.png", dpi=150)
    plt.close(fig)
    print("  ✓  holiday_effect.png")


def run_eda(path: str = "data/raw/sales_data.csv") -> None:
    print("\n📊  Running Exploratory Data Analysis …\n")
    df = load(path)

    print(f"\nShape       : {df.shape}")
    print(f"Columns     : {list(df.columns)}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nBasic stats:\n{df.describe().round(2)}\n")

    plot_sales_distribution(df)
    plot_sales_by_category(df)
    plot_sales_by_region(df)
    plot_correlation_heatmap(df)
    plot_price_vs_sales(df)
    plot_discount_vs_sales(df)
    plot_monthly_trend(df)
    plot_holiday_effect(df)

    print(f"\n✅  All EDA plots saved to → {PLOT_DIR}/\n")


if __name__ == "__main__":
    run_eda()
