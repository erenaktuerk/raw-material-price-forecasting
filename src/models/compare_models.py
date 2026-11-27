# src/models/compare_models.py
from src.data.data_preprocessing import preprocessing_pipeline
from src.models.feature_engineering import add_time_series_features
from src.models.time_series_baseline import naive_last_value_forecast
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
import numpy as np

def evaluate(y_true, preds):
   mae = np.mean(np.abs(y_true - preds))
   rmse = np.sqrt(np.mean((y_true - preds) ** 2))
   return round(float(mae), 4), round(float(rmse), 4)

def run_model_comparison(product_name="PU"):
   print("🚀 Starte Model Comparison...\n")
   # -------------------------
   # Load Data
   # -------------------------
   df = preprocessing_pipeline()
   df = df[df["product"] == product_name].sort_values("month")
   # -------------------------
   # Feature Engineering
   # -------------------------
   df_features = add_time_series_features(df)
   # -------------------------
   # Split
   # -------------------------
   train_df = df_features[df_features["month"] < "2025-01-01"]
   test_df  = df_features[df_features["month"] >= "2025-01-01"]
   print(f"Train size: {len(train_df)}")
   print(f"Test size: {len(test_df)}\n")
   # -------------------------
   # Feature Columns
   # -------------------------
   feature_cols = [
       "lag_1",
       "lag_3",
       "lag_6",
       "rolling_mean_3",
       "rolling_std_3",
       "month_num"
   ]
   X_train = train_df[feature_cols]
   y_train = train_df["price"]
   X_test = test_df[feature_cols]
   y_test = test_df["price"]
   # -------------------------
   # 1. Naive Baseline
   # -------------------------
   naive_preds = naive_last_value_forecast(train_df, test_df)
   naive_mae, naive_rmse = evaluate(y_test.values, naive_preds)
   # -------------------------
   # 2. Linear Regression
   # -------------------------
   lr = LinearRegression()
   lr.fit(X_train, y_train)
   lr_preds = lr.predict(X_test)
   lr_mae, lr_rmse = evaluate(y_test, lr_preds)
   # -------------------------
   # 3. XGBoost
   # -------------------------
   xgb = XGBRegressor(
       n_estimators=100,
       max_depth=3,
       learning_rate=0.1,
       objective="reg:squarederror",
       random_state=42
   )
   xgb.fit(X_train, y_train)
   xgb_preds = xgb.predict(X_test)
   xgb_mae, xgb_rmse = evaluate(y_test, xgb_preds)
   # -------------------------
   # Results
   # -------------------------
   print("===== MODEL COMPARISON =====\n")
   print("Naive Baseline")
   print(f"MAE:  {naive_mae}")
   print(f"RMSE: {naive_rmse}\n")
   print("Linear Regression")
   print(f"MAE:  {lr_mae}")
   print(f"RMSE: {lr_rmse}\n")
   print("XGBoost")
   print(f"MAE:  {xgb_mae}")
   print(f"RMSE: {xgb_rmse}\n")
   # Improvement vs baseline
   improvement = ((naive_mae - lr_mae) / naive_mae) * 100
   print("📈 Improvement (Linear vs Naive):")
   print(f"{round(improvement, 2)} % better\n")

if __name__ == "__main__":
   run_model_comparison()

# run: python src/models/compare_models.py