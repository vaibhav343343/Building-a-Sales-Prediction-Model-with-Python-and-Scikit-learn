"""
predict.py
────────────────────────────────────────────────────────────────
Loads the saved best model and runs inference on new input data.

Usage (command line):
  python src/predict.py

Or import and use predict_single() / predict_batch() in other scripts.
"""

import joblib
import pandas as pd
import numpy as np
import os


MODEL_PATH = "outputs/models/best_model.pkl"


def load_model(path: str = MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No trained model found at '{path}'. "
            "Run 'python src/train.py' first."
        )
    artifact = joblib.load(path)
    return artifact["model"], artifact["features"]


def preprocess_input(raw_data: dict, feature_names: list) -> pd.DataFrame:
    """
    Converts a raw input dictionary into the encoded feature vector
    expected by the trained model.

    raw_data keys expected:
      store_id, product_category, region, year, month,
      base_price, discount_pct, competitor_price,
      customer_traffic, marketing_spend
    """
    raw = raw_data.copy()
    # Derived features (same logic as preprocess.py)
    raw["is_holiday_season"] = int(raw["month"] in [11, 12])
    raw["price_gap"]         = raw["competitor_price"] - raw["base_price"]
    raw["effective_price"]   = raw["base_price"] * (1 - raw["discount_pct"] / 100)

    season_map = {
        1: "Winter", 2: "Winter", 3: "Spring",
        4: "Spring", 5: "Spring", 6: "Summer",
        7: "Summer", 8: "Summer", 9: "Autumn",
       10: "Autumn",11: "Winter",12: "Winter",
    }
    raw["season"] = season_map[raw["month"]]

    # One-hot encoding (must match training encoding)
    CATEGORIES = ["Electronics", "Clothing", "Groceries", "Sports", "Home"]
    REGIONS    = ["North", "South", "East", "West"]
    SEASONS    = ["Winter", "Spring", "Summer", "Autumn"]

    # product_category dummies (drop_first → drop Electronics)
    for cat in CATEGORIES[1:]:
        raw[f"product_category_{cat}"] = int(raw["product_category"] == cat)

    # region dummies (drop_first → drop East)
    for reg in REGIONS[1:]:
        raw[f"region_{reg}"] = int(raw["region"] == reg)

    # season dummies (drop_first → drop Autumn)
    for sea in SEASONS[1:]:
        raw[f"season_{sea}"] = int(raw["season"] == sea)

    # Remove original string columns
    for col in ["product_category", "region", "season"]:
        raw.pop(col, None)

    df = pd.DataFrame([raw])

    # Align columns with training feature set
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_names]

    return df


def predict_single(raw_input: dict) -> int:
    model, features = load_model()
    X = preprocess_input(raw_input, features)
    pred = model.predict(X)[0]
    return max(1, int(round(pred)))


def predict_batch(inputs: list[dict]) -> list[int]:
    model, features = load_model()
    rows = [preprocess_input(inp, features) for inp in inputs]
    X    = pd.concat(rows, ignore_index=True)
    preds = model.predict(X)
    return [max(1, int(round(p))) for p in preds]


# ── Demo CLI ───────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🔮  Sales Prediction — Inference Demo\n")
    print("=" * 55)

    sample_inputs = [
        {
            "store_id": 5, "product_category": "Electronics", "region": "North",
            "year": 2024, "month": 12,
            "base_price": 299.99, "discount_pct": 20.0,
            "competitor_price": 315.00,
            "customer_traffic": 3500, "marketing_spend": 8000,
        },
        {
            "store_id": 12, "product_category": "Groceries", "region": "South",
            "year": 2024, "month": 6,
            "base_price": 25.00, "discount_pct": 5.0,
            "competitor_price": 27.50,
            "customer_traffic": 2000, "marketing_spend": 2000,
        },
        {
            "store_id": 3, "product_category": "Clothing", "region": "East",
            "year": 2024, "month": 11,
            "base_price": 89.99, "discount_pct": 35.0,
            "competitor_price": 95.00,
            "customer_traffic": 4200, "marketing_spend": 12000,
        },
    ]

    for i, inp in enumerate(sample_inputs, 1):
        pred = predict_single(inp)
        print(f"\n  Sample {i}:")
        print(f"    Store #{inp['store_id']} | {inp['product_category']} | {inp['region']}")
        print(f"    Month: {inp['month']}/{inp['year']}  |  "
              f"Price: ${inp['base_price']}  |  Discount: {inp['discount_pct']}%  |  "
              f"Traffic: {inp['customer_traffic']:,}")
        print(f"    ➜  Predicted Weekly Sales: {pred} units")

    print("\n" + "=" * 55)
    print("✅  Inference complete.\n")
