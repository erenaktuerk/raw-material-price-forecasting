# src/models/walk_forward_evaluation.py
from src.data.data_preprocessing import preprocessing_pipeline
from src.models.feature_engineering import add_time_series_features
from src.models.time_series_baseline import naive_last_value_forecast
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
def evaluate(y_true, preds):
   mae = np.mean(np.abs(y_true - preds))
   rmse = np.sqrt(np.mean((y_true - preds) ** 2))
   return round(float(mae), 4), round(float(rmse), 4)
def plot_walk_forward(test_df, preds_dict):
   """
   Plot Walk-Forward Predictions vs True Prices.
   preds_dict = {
       'Naive': naive_preds_list,
       'Linear': lr_preds_list,
       'XGBoost': xgb_preds_list
   }
   """
   plt.figure(figsize=(12,6))
   plt.plot(test_df["month"], test_df["price"], label="True Price", color="black", marker="o")
   colors = {"Naive": "orange", "Linear": "blue", "XGBoost": "green"}
   for model_name, preds in preds_dict.items():
       plt.plot(test_df["month"], preds, label=model_name, color=colors[model_name], linestyle="--", marker="x")
   plt.title("Walk-Forward Predictions vs True Prices")
   plt.xlabel("Month")
   plt.ylabel("Price")
   plt.xticks(rotation=45)
   plt.legend()
   plt.tight_layout()
   plt.show()
def walk_forward_evaluation(product_name="PU", initial_train_end="2024-06-01"):
   print("🚀 Starte Walk-Forward Evaluation...\n")
   df = preprocessing_pipeline()
   df = df[df["product"] == product_name].sort_values("month")
   df_features = add_time_series_features(df)
   # Feature Columns
   feature_cols = [
       "lag_1",
       "lag_3",
       "lag_6",
       "rolling_mean_3",
       "rolling_std_3",
       "month_num"
   ]
   # Startpunkt für Training
   train_end = pd.to_datetime(initial_train_end)
   # Listen für Metriken und Vorhersagen
   maes_lr, rmses_lr = [], []
   maes_xgb, rmses_xgb = [], []
   maes_naive, rmses_naive = [], []
   lr_preds_list = []
   xgb_preds_list = []
   naive_preds_list = []
   test_df = df_features[df_features["month"] > train_end]
   for i in range(len(test_df)):
       current_test = test_df.iloc[[i]]
       train_df = df_features[df_features["month"] <= current_test["month"].values[0]]
       X_train = train_df[feature_cols]
       y_train = train_df["price"]
       X_test = current_test[feature_cols]
       y_test = current_test["price"]
       # 1. Naive
       naive_preds = naive_last_value_forecast(train_df, current_test)
       naive_mae, naive_rmse = evaluate(y_test.values, naive_preds)
       maes_naive.append(naive_mae)
       rmses_naive.append(naive_rmse)
       naive_preds_list.append(naive_preds[0])
       # 2. Linear Regression
       lr = LinearRegression()
       lr.fit(X_train, y_train)
       lr_preds = lr.predict(X_test)
       lr_mae, lr_rmse = evaluate(y_test, lr_preds)
       maes_lr.append(lr_mae)
       rmses_lr.append(lr_rmse)
       lr_preds_list.append(lr_preds[0])
       # 3. XGBoost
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
       maes_xgb.append(xgb_mae)
       rmses_xgb.append(xgb_rmse)
       xgb_preds_list.append(xgb_preds[0])
   # Ergebnisse zusammenfassen
   print("===== WALK-FORWARD RESULTS =====\n")
   print("Naive Baseline")
   print(f"MAE:  {round(np.mean(maes_naive), 4)}")
   print(f"RMSE: {round(np.mean(rmses_naive), 4)}\n")
   print("Linear Regression")
   print(f"MAE:  {round(np.mean(maes_lr), 4)}")
   print(f"RMSE: {round(np.mean(rmses_lr), 4)}\n")
   print("XGBoost")
   print(f"MAE:  {round(np.mean(maes_xgb), 4)}")
   print(f"RMSE: {round(np.mean(rmses_xgb), 4)}\n")
   # Verbesserung nur anzeigen, wenn Naive MAE != 0
   naive_mean_mae = np.mean(maes_naive)
   if naive_mean_mae != 0:
       improvement = ((naes_mean_mae - np.mean(maes_lr)) / naive_mean_mae) * 100
       print("📈 Improvement (Linear vs Naive):")
       print(f"{round(improvement, 2)} % better\n")
   # Plot
   plot_walk_forward(test_df, {
       "Naive": naive_preds_list,
       "Linear": lr_preds_list,
       "XGBoost": xgb_preds_list
   })
if __name__ == "__main__":
   walk_forward_evaluation()