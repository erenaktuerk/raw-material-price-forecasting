# src/data/data_preprocessing.py

import pandas as pd

from src.data.preprocess import (
    preprocess_preisspiegel,
    preprocess_rohstoffe
)

from src.data.feature_engineering import (
    merge_product_with_rohstoffe
)


def preprocessing_pipeline():
    """
    Complete preprocessing pipeline:
    - Load and preprocess price data
    - Load and preprocess raw material data
    - Merge both datasets
    - Clean final dataset for ML usage

    Returns
    -------
    pd.DataFrame
        Cleaned and ML-ready dataset
    """

    print("📦 Lade und preprocess Preisspiegel...")
    price_df = preprocess_preisspiegel("data/raw/BI_DEK Preisspiegel.xlsm")

    print("📦 Lade und preprocess Rohstoffe...")
    rohstoff_df = preprocess_rohstoffe("data/raw/Rohstoffdaten.xlsx")

    print("🔗 Merge Preise mit Rohstoffen...")
    merged_df = merge_product_with_rohstoffe(price_df, rohstoff_df)

    # ---------------------------------------------------
    # FINAL DATA CLEANING (ML-READY)
    # ---------------------------------------------------

    print("🧹 Starte finale Datensäuberung...")

    # 1️⃣ Sort by time
    merged_df = merged_df.sort_values("month")

    # 2️⃣ Remove rows without price (cannot train without target)
    before_rows = len(merged_df)
    merged_df = merged_df.dropna(subset=["price"])
    after_rows = len(merged_df)

    print(f"   ➜ Entfernte {before_rows - after_rows} Zeilen ohne Preis")

    # 3️⃣ Remove duplicates (month + product combination must be unique)
    before_rows = len(merged_df)
    merged_df = merged_df.drop_duplicates(subset=["month", "product"])
    after_rows = len(merged_df)

    print(f"   ➜ Entfernte {before_rows - after_rows} doppelte Einträge")

    # 4️⃣ Ensure datetime consistency
    merged_df["month"] = pd.to_datetime(
        merged_df["month"],
        errors="coerce"
    )

    # 5️⃣ Optional: Drop rows where ALL raw material columns are NaN
    rohstoff_columns = merged_df.columns.difference(
        ["month", "product", "price"]
    )

    merged_df = merged_df.dropna(
        subset=rohstoff_columns,
        how="all"
    )

    print("✅ Datensatz ML-ready.")
    print(f"   ➜ Final Shape: {merged_df.shape}")

    return merged_df