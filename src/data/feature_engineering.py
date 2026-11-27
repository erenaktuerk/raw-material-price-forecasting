# src/data/feature_engineering.py

def create_lag_features(df, column, lags=[1,2,3,6]):
    for lag in lags:
        df[f"{column}lag{lag}"] = df[column].shift(lag)
    return df


def merge_product_with_rohstoffe(price_df, rohstoff_df):
    merged = price_df.merge(
        rohstoff_df,
        left_on="month",
        right_on="date",
        how="left"
    )
    return merged