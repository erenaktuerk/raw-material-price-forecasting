#/data/load_data.py
import pandas as pd
from src.config.constants import *

def load_rohstoffe(path):
    df = pd.read_excel(
        path,
        sheet_name=ROHSTOFF_SHEET,
        skiprows=1
    )

    df.rename(columns={df.columns[0]: "date"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)

    return df


def load_zuordnung(path):
    return pd.read_excel(path, sheet_name=ZUORDNUNG_SHEET)


def load_preisspiegel_sheet(path, sheet_name):
    df = pd.read_excel(
        path,
        sheet_name=sheet_name,
        header=None
    )

    df = df.iloc[PREISSPIEGEL_START_ROW:, :]

    df = df.iloc[:, PREISSPIEGEL_MONTH_COLUMN:]

    df.rename(columns={df.columns[0]: "month"}, inplace=True)

    return df