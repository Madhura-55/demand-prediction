import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error
from prophet import Prophet
import joblib

from data_pipeline import load_daily_demand
from feature_engineering import build_features

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

def evaluate_metrics(y_true, y_pred, model_name="Model"):
    # Avoid division by zero in MAPE by adding a small epsilon
    y_true_safe = np.where(y_true == 0, 1e-6, y_true)
    mape = mean_absolute_percentage_error(y_true_safe, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    print(f"--- {model_name} Evaluation ---")
    print(f"MAPE: {mape:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}\n")
    return {"mape": mape, "rmse": rmse, "mae": mae}

def train_prophet(df):
    """
    Train a Prophet model as a strong baseline for seasonality.
    Since Prophet trains per time-series, we will train a global model or evaluate on a sample.
    For simplicity in a unified catalog, we train one Prophet model per product or an aggregated one.
    Here we evaluate it on the global aggregated demand just as a baseline.
    """
    print("Training Prophet baseline on global aggregated demand...")
    global_demand = df.groupby('date')['quantity'].sum().reset_index()
    global_demand.columns = ['ds', 'y']
    
    train_size = int(len(global_demand) * 0.9)
    train = global_demand.iloc[:train_size]
    test = global_demand.iloc[train_size:]
    
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
    model.fit(train)
    
    forecast = model.predict(test[['ds']])
    evaluate_metrics(test['y'].values, forecast['yhat'].values, "Prophet Global Baseline")
    
    # Save global prophet model (optional, we use XGBoost for per-product API)
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODELS_DIR, 'prophet_global.pkl'))

def train_xgboost(featured_df):
    """
    Train XGBoost regressor on engineered features.
    """
    print("Training XGBoost per-product model...")
    # Sort by date
    featured_df = featured_df.sort_values(by='date')
    
    # Train-test split (Last 30 days as test)
    split_date = featured_df['date'].max() - pd.Timedelta(days=30)
    
    train_df = featured_df[featured_df['date'] < split_date]
    test_df = featured_df[featured_df['date'] >= split_date]
    
    features = [
        'day_of_week', 'day_of_month', 'month', 'is_weekend',
        'lag_1', 'lag_7', 'lag_14', 'lag_30',
        'rolling_mean_7', 'rolling_mean_30', 'rolling_std_7'
    ]
    
    X_train = train_df[features]
    y_train = train_df['target']
    
    X_test = test_df[features]
    y_test = test_df['target']
    
    model = xgb.XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50
    )
    
    y_pred = model.predict(X_test)
    y_pred = np.maximum(0, y_pred) # Demand cannot be negative
    
    evaluate_metrics(y_test.values, y_pred, "XGBoost Regressor")
    
    # Save the model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save_model(os.path.join(MODELS_DIR, 'xgboost_demand.json'))
    print(f"Model saved to {os.path.join(MODELS_DIR, 'xgboost_demand.json')}")

if __name__ == "__main__":
    print("Starting ML Training Pipeline...")
    raw_df = load_daily_demand()
    if raw_df.empty:
        print("No data to train on. Exiting.")
        exit(0)
        
    train_prophet(raw_df)
    
    feat_df = build_features(raw_df)
    train_xgboost(feat_df)
    print("Pipeline finished successfully.")
