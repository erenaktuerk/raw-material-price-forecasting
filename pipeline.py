from src.data.preprocess import preprocess_preisspiegel, preprocess_rohstoffe
from src.data.feature_engineering import merge_product_with_rohstoffe

def run_pipeline():

    price_df = preprocess_preisspiegel("data/raw/BI_DEK_Preisspiegel.xlsx")
    roh_df = preprocess_rohstoffe("data/raw/Rohstoffdaten.xlsx")

    merged = merge_product_with_rohstoffe(price_df, roh_df)

    merged.to_csv("data/processed/final_dataset.csv", index=False)

    print("Pipeline finished successfully.")