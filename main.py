import os
import datetime
import pandas as pd
import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pymongo import MongoClient

from data_pipeline import load_daily_demand, get_db_connection
from feature_engineering import build_features

app = FastAPI(title="Deligo Demand Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'xgboost_demand.json')

model = xgb.XGBRegressor()
model_loaded = False

# Cache the daily demand data so we don't reload from MongoDB on every request
_cached_demand_df = None
_cache_timestamp = None
CACHE_TTL_SECONDS = 300  # refresh cache every 5 minutes


def _get_demand_data():
    """Return cached daily demand DataFrame, refreshing if stale."""
    global _cached_demand_df, _cache_timestamp
    now = datetime.datetime.now()
    if _cached_demand_df is None or _cache_timestamp is None or (now - _cache_timestamp).total_seconds() > CACHE_TTL_SECONDS:
        print("Loading demand data from MongoDB (cache miss)...")
        _cached_demand_df = load_daily_demand()
        _cache_timestamp = now
        print(f"Cached {len(_cached_demand_df)} rows.")
    return _cached_demand_df


@app.on_event("startup")
def load_model():
    global model_loaded
    if os.path.exists(MODEL_PATH):
        model.load_model(MODEL_PATH)
        model_loaded = True
        print("XGBoost model loaded successfully.")
    else:
        print("Warning: XGBoost model not found. Please run train.py first.")
    # Pre-warm the cache on startup
    _get_demand_data()


def get_product_history(product_id: str):
    """Fetch the historical daily demand for a single product from cache."""
    df = _get_demand_data()
    if df.empty:
        return pd.DataFrame()
    return df[df['product_id'] == product_id].copy()


@app.get("/api/forecast/{product_id}")
def get_forecast(product_id: str, days: int = 7):
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not trained/loaded.")

    df = get_product_history(product_id)
    if df.empty:
        raise HTTPException(status_code=404, detail="No historical data found for product.")

    forecasts = []
    current_history = df.copy()
    # Ensure quantity is float so we can assign float predictions
    current_history['quantity'] = current_history['quantity'].astype(float)
    last_date = current_history['date'].max()

    for i in range(days):
        target_date = last_date + pd.Timedelta(days=1)

        dummy_row = pd.DataFrame([{
            'product_id': product_id,
            'date': target_date,
            'quantity': 0.0
        }])
        current_history = pd.concat([current_history, dummy_row], ignore_index=True)

        feat_df = build_features(current_history)

        target_row = feat_df[feat_df['date'] == target_date].iloc[-1]

        features = [
            'day_of_week', 'day_of_month', 'month', 'is_weekend',
            'lag_1', 'lag_7', 'lag_14', 'lag_30',
            'rolling_mean_7', 'rolling_mean_30', 'rolling_std_7'
        ]

        X_pred = pd.DataFrame([target_row[features]])

        pred_val = model.predict(X_pred)[0]
        pred_val = max(0, pred_val)

        forecasts.append({
            "date": target_date.strftime("%Y-%m-%d"),
            "predicted_demand": round(float(pred_val), 2)
        })

        current_history.loc[current_history['date'] == target_date, 'quantity'] = pred_val
        last_date = target_date

    # Get last 90 days of history for the chart
    recent_history = df.sort_values(by='date').tail(90)
    history_data = [
        {
            "date": row['date'].strftime("%Y-%m-%d"),
            "historical_demand": int(row['quantity'])
        }
        for _, row in recent_history.iterrows()
    ]

    return {
        "product_id": product_id,
        "forecast_days": days,
        "history": history_data,
        "forecasts": forecasts,
        "total_predicted_demand": sum([f["predicted_demand"] for f in forecasts])
    }


@app.get("/api/stock-alerts")
def get_stock_alerts(days: int = 7, seller_id: str = None):
    """
    Find products where the 7-day predicted demand exceeds current stock.
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not trained/loaded.")

    client, db = get_db_connection()

    query = {}
    if seller_id:
        from bson import ObjectId
        query["sellerId"] = ObjectId(seller_id)

    products_cursor = db.products.find(query, {"name": 1, "stock": 1, "sellerId": 1})

    alerts = []

    all_prods = list(products_cursor)
    # If no seller_id, limit to 5 random products for performance
    if not seller_id and len(all_prods) > 5:
        import random
        sample_prods = random.sample(all_prods, 5)
    else:
        sample_prods = all_prods

    for p in sample_prods:
        pid = str(p["_id"])
        stock = p.get("stock", 0)
        try:
            forecast_data = get_forecast(pid, days=days)
            total_demand = forecast_data["total_predicted_demand"]
            if total_demand > stock:
                alerts.append({
                    "product_id": pid,
                    "name": p.get("name", "Unknown"),
                    "current_stock": stock,
                    "predicted_demand_7d": round(total_demand, 1),
                    "shortfall": round(total_demand - stock, 1)
                })
        except Exception as e:
            pass

    client.close()
    return {"alerts": sorted(alerts, key=lambda x: x["shortfall"], reverse=True)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8004, reload=True)
