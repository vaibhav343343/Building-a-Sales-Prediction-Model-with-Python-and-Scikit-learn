"""
generate_data.py
────────────────────────────────────────────────────────────────
Generates a realistic synthetic retail sales dataset and saves it
to data/raw/sales_data.csv

Features engineered:
  - store_id          : unique store identifier
  - product_category  : Electronics / Clothing / Groceries / Sports / Home
  - month             : 1–12
  - year              : 2021–2023
  - base_price        : listed price of the product (USD)
  - discount_pct      : promotional discount percentage (0–40%)
  - competitor_price  : competitor's equivalent product price (USD)
  - customer_traffic  : weekly foot traffic at the store
  - is_holiday_season : 1 if Nov–Dec, 0 otherwise
  - marketing_spend   : weekly marketing budget (USD)
  - region            : North / South / East / West

Target:
  - sales_units       : units sold per week (what we predict)
"""

import numpy as np
import pandas as pd
import os

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

N_RECORDS = 5000

CATEGORIES = ["Electronics", "Clothing", "Groceries", "Sports", "Home"]
REGIONS    = ["North", "South", "East", "West"]
N_STORES   = 20

# ── Base sensitivity per category ─────────────────────────────
CATEGORY_BASE = {
    "Electronics": 80,
    "Clothing":    150,
    "Groceries":   400,
    "Sports":      100,
    "Home":        60,
}


def generate_dataset(n: int = N_RECORDS) -> pd.DataFrame:
    store_ids   = np.random.randint(1, N_STORES + 1, size=n)
    categories  = np.random.choice(CATEGORIES, size=n)
    years       = np.random.choice([2021, 2022, 2023], size=n)
    months      = np.random.randint(1, 13, size=n)
    regions     = np.random.choice(REGIONS, size=n)

    base_price        = np.round(np.random.uniform(10, 500, size=n), 2)
    discount_pct      = np.round(np.random.uniform(0, 40, size=n), 1)
    competitor_price  = np.round(base_price * np.random.uniform(0.85, 1.20, size=n), 2)
    customer_traffic  = np.random.randint(200, 5000, size=n)
    marketing_spend   = np.round(np.random.uniform(500, 15000, size=n), 2)
    is_holiday_season = ((months == 11) | (months == 12)).astype(int)

    # ── Simulate realistic sales physics ──────────────────────
    category_base = np.array([CATEGORY_BASE[c] for c in categories])

    price_effect       = -0.15  * base_price
    discount_effect    =  2.8   * discount_pct
    competitor_effect  =  0.12  * (competitor_price - base_price)
    traffic_effect     =  0.05  * customer_traffic
    holiday_effect     =  50    * is_holiday_season
    marketing_effect   =  0.004 * marketing_spend
    noise              = np.random.normal(0, 25, size=n)

    sales_units = (
        category_base
        + price_effect
        + discount_effect
        + competitor_effect
        + traffic_effect
        + holiday_effect
        + marketing_effect
        + noise
    ).clip(1).astype(int)

    df = pd.DataFrame({
        "store_id":          store_ids,
        "product_category":  categories,
        "region":            regions,
        "year":              years,
        "month":             months,
        "base_price":        base_price,
        "discount_pct":      discount_pct,
        "competitor_price":  competitor_price,
        "customer_traffic":  customer_traffic,
        "marketing_spend":   marketing_spend,
        "is_holiday_season": is_holiday_season,
        "sales_units":       sales_units,
    })

    return df


if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    df = generate_dataset(N_RECORDS)
    out_path = "data/raw/sales_data.csv"
    df.to_csv(out_path, index=False)
    print(f"✅  Dataset saved → {out_path}  ({len(df):,} rows × {df.shape[1]} columns)")
    print(df.describe().round(2).to_string())
