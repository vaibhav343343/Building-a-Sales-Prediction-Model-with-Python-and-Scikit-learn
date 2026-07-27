"""
preprocess.py
────────────────────────────────────────────────────────────────
Loads raw sales data, cleans it, engineers features, and
saves the processed dataset to data/processed/sales_processed.csv

Steps:
  1. Load raw CSV
  2. Drop duplicates & handle missing values
  3. Feature engineering  (price_gap, effective_price, season)
  4. One-hot encode categoricals
  5. Save processed data
"""

import pandas as pd
import numpy as np
import os


def load_raw(path: str = "data/raw/sales_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"📂  Loaded raw data: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    df = df.dropna()
    after = len(df)
    print(f"🧹  Cleaned: removed {before - after} rows  ({after:,} remaining)")
    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    # Price competitiveness gap
    df["price_gap"] = df["competitor_price"] - df["base_price"]

    # Effective price after discount
    df["effective_price"] = df["base_price"] * (1 - df["discount_pct"] / 100)

    # Season label  (meteorological quarters)
    season_map = {
        1: "Winter", 2: "Winter", 3: "Spring",
        4: "Spring", 5: "Spring", 6: "Summer",
        7: "Summer", 8: "Summer", 9: "Autumn",
       10: "Autumn",11: "Winter",12: "Winter",
    }
    df["season"] = df["month"].map(season_map)

    # Revenue proxy
    df["revenue_proxy"] = df["effective_price"] * df["sales_units"]

    print("⚙️   Feature engineering complete  →  new columns: price_gap, effective_price, season, revenue_proxy")
    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    cat_cols = ["product_category", "region", "season"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    print(f"🔢  After encoding: {df.shape[1]} columns")
    return df


def save_processed(df: pd.DataFrame, path: str = "data/processed/sales_processed.csv") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"💾  Processed data saved → {path}")


def run_pipeline(raw_path: str = "data/raw/sales_data.csv",
                 out_path: str = "data/processed/sales_processed.csv") -> pd.DataFrame:
    df = load_raw(raw_path)
    df = clean(df)
    df = engineer_features(df)
    df = encode(df)
    save_processed(df, out_path)
    return df


if __name__ == "__main__":
    run_pipeline()
