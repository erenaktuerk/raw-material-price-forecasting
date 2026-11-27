# src/models/feature_engineering.py

import pandas as pd


def add_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds time-series features for forecasting.

    Features:
    - Lag 1 -> Preis letzter Monat
    - Lag 3 -> Preis vor 3 Monaten
    - Lag 6 -> Preis vor 6 Monaten
    - Rolling mean (3) -> Durchschnitt der letzten 3 Monate
    - Rolling std (3) -> Volatilität der letzten 3 Monate
    - Month as numeric feature -> Saison
Model learns sth like "if price was at x 6 months and trend increases -> price keeps increasing 
or: if Rolling Mean decreases -> trend keeps rising
 
    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns ['month', 'price']

    Returns
    -------
    pd.DataFrame
        DataFrame with new features
    """

    df = df.sort_values("month").copy()

    # -------------------------
    # Lag Features
    # -------------------------
    df["lag_1"] = df["price"].shift(1)
    df["lag_3"] = df["price"].shift(3)
    df["lag_6"] = df["price"].shift(6)

    # -------------------------
    # Rolling Features
    # -------------------------
    df["rolling_mean_3"] = df["price"].rolling(window=3).mean()
    df["rolling_std_3"] = df["price"].rolling(window=3).std()

    # -------------------------
    # Time Feature
    # -------------------------
    df["month_num"] = df["month"].dt.month

    # Remove rows with NaN (created by lags/rolling)
    df = df.dropna().reset_index(drop=True)

    return df