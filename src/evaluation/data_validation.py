# src/evaluation/data_validation.py

import pandas as pd


def validate_dataframe(df: pd.DataFrame):
    """
    Performs structured validation checks on the final ML dataset.

    Checks:
    - General dataframe info
    - Missing values
    - True duplicate keys (month + product)
    - Time range consistency
    - Product distribution
    - Statistical overview
    """

    print("\n===== DATA VALIDATION REPORT =====")

    # ---------------------------------------------------
    # GENERAL INFO
    # ---------------------------------------------------
    print("\n📌 Allgemeine Infos:")
    print(df.info())

    # ---------------------------------------------------
    # HEAD
    # ---------------------------------------------------
    print("\n📌 Erste 5 Zeilen:")
    print(df.head())

    # ---------------------------------------------------
    # MISSING VALUES
    # ---------------------------------------------------
    print("\n📌 Fehlende Werte pro Spalte:")
    missing = df.isnull().sum()
    print(missing)

    # ---------------------------------------------------
    # DUPLICATE CHECK (CORRECT PRIMARY KEY)
    # ---------------------------------------------------
    print("\n📌 Doppelte (month, product)-Kombinationen:")

    if {"month", "product"}.issubset(df.columns):
        duplicates = df.duplicated(subset=["month", "product"]).sum()
        print(f"Echte Duplikate: {duplicates}")

        if duplicates > 0:
            print("⚠️ WARNUNG: Es existieren doppelte Primärschlüssel!")
        else:
            print("✅ Keine doppelten Primärschlüssel gefunden.")
    else:
        print("⚠️ month oder product Spalte fehlt.")

    # ---------------------------------------------------
    # TIME RANGE CHECK
    # ---------------------------------------------------
    if "month" in df.columns:
        print("\n📌 Zeitbereich:")
        print(f"Von: {df['month'].min()}")
        print(f"Bis: {df['month'].max()}")

    # ---------------------------------------------------
    # PRODUCT DISTRIBUTION
    # ---------------------------------------------------
    if "product" in df.columns:
        print("\n📌 Anzahl Beobachtungen pro Produkt:")
        print(df["product"].value_counts())

    # ---------------------------------------------------
    # STATISTICAL OVERVIEW
    # ---------------------------------------------------
    print("\n📌 Statistische Übersicht:")
    print(df.describe())

    print("\n===== VALIDATION DONE =====")