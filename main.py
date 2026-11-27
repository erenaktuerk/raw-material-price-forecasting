# main.py

from src.data.data_preprocessing import preprocessing_pipeline
from src.evaluation.data_validation import validate_dataframe


def main():
    print("🚀 Starte Preprocessing Pipeline...")

    df = preprocessing_pipeline()

    print("\n✅ Preprocessing abgeschlossen.")
    print(f"Shape des finalen DataFrames: {df.shape}")

    print("\n🔎 Starte Datenvalidierung...")
    validate_dataframe(df)

    print("\n🎉 Pipeline erfolgreich durchgelaufen.")


if __name__ == "__main__":
    main()