import pandas as pd
import numpy as np
from src.config.constants import *


# Mapping deutscher Monatskürzel → Monatsnummer
GERMAN_MONTH_MAP = {
    "JAN": "01",
    "FEB": "02",
    "MAR": "03",
    "APR": "04",
    "MAI": "05",
    "JUN": "06",
    "JUL": "07",
    "AUG": "08",
    "SEP": "09",
    "OKT": "10",
    "NOV": "11",
    "DEZ": "12",
}


def clean_price_column(series):
    return (
        series.astype(str)
        .str.replace("EUR", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.strip()
        .replace("", np.nan)
        .astype(float)
    )


def convert_german_month(series):
    """
    Converts values like 'NOV 2024' into datetime (2024-11-01).
    """
    series = series.astype(str).str.upper().str.strip()

    # Split into month and year
    split_df = series.str.split(" ", expand=True)

    month = split_df[0].map(GERMAN_MONTH_MAP)
    year = split_df[1]

    # Build ISO format YYYY-MM-01
    formatted = year + "-" + month + "-01"

    return pd.to_datetime(formatted, format="%Y-%m-%d", errors="coerce")


def preprocess_preisspiegel(path):
    from src.data.load_data import load_preisspiegel_sheet

    all_products = []

    for product in PRODUCT_SHEETS:
        df = load_preisspiegel_sheet(path, product)

        # ✅ Neue saubere Datumsumwandlung
        df["month"] = convert_german_month(df["month"])

        value_columns = df.columns[1:]

        df_long = df.melt(
            id_vars=["month"],
            value_vars=value_columns,
            var_name="series",
            value_name="price"
        )

        df_long["price"] = clean_price_column(df_long["price"])
        df_long["product"] = product

        all_products.append(df_long[["month", "product", "price"]])

    final_df = pd.concat(all_products)
    final_df = final_df.dropna(subset=["month"])

    return final_df


def preprocess_rohstoffe(path):
    from src.data.load_data import load_rohstoffe

    df = load_rohstoffe(path)

    df = df.replace(",", ".", regex=True)

    for col in df.columns[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df