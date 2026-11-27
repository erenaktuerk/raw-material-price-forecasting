# src/models/time_series_baseline.py

import pandas as pd
import numpy as np


def time_based_split(df: pd.DataFrame, split_date: str):
    """
    Chronological train/test split.

    Parameters
    ----------
    df : pd.DataFrame
    split_date : str (YYYY-MM-DD)

    Returns
    -------
    train_df : pd.DataFrame
    test_df  : pd.DataFrame
    """

    split_date = pd.to_datetime(split_date)

    train_df = df[df["month"] < split_date].copy()
    test_df = df[df["month"] >= split_date].copy()

    return train_df, test_df


def naive_last_value_forecast(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Naive baseline forecast:
    price_t = price_(t-1)
    """

    train_df = train_df.sort_values("month")
    test_df = test_df.sort_values("month")

    last_train_price = train_df["price"].iloc[-1]

    predictions = []
    previous_price = last_train_price

    for actual_price in test_df["price"]:
        predictions.append(previous_price)
        previous_price = actual_price  # recursive update

    return np.array(predictions)


def evaluate_forecast(y_true, y_pred):
    """
    Calculates MAE and RMSE.
    """

    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    return {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
    }