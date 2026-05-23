import pandas as pd
import numpy as np

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a DataFrame with columns: ['product_id', 'date', 'quantity']
    where dates are continuous per product.
    Returns DataFrame with engineered features for ML.
    """
    print("Building features...")
    df = df.sort_values(by=['product_id', 'date']).copy()
    
    # Target variable (we predict demand)
    df['target'] = df['quantity']
    
    # Calendar Features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    df['month'] = df['date'].dt.month
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Time Series Lags (we use 7, 14, 30 to prevent data leakage and capture cycles)
    # Note: to predict t+1, we use data up to t.
    df['lag_1'] = df.groupby('product_id')['quantity'].shift(1)
    df['lag_7'] = df.groupby('product_id')['quantity'].shift(7)
    df['lag_14'] = df.groupby('product_id')['quantity'].shift(14)
    df['lag_30'] = df.groupby('product_id')['quantity'].shift(30)
    
    # Rolling Statistics
    df['rolling_mean_7'] = df.groupby('product_id')['lag_1'].transform(lambda x: x.rolling(window=7, min_periods=1).mean())
    df['rolling_mean_30'] = df.groupby('product_id')['lag_1'].transform(lambda x: x.rolling(window=30, min_periods=1).mean())
    df['rolling_std_7'] = df.groupby('product_id')['lag_1'].transform(lambda x: x.rolling(window=7, min_periods=1).std().fillna(0))
    
    # Drop NaNs that resulted from shifts (first 30 days will be dropped)
    df = df.dropna().reset_index(drop=True)
    
    print(f"Feature engineering complete. DataFrame shape: {df.shape}")
    return df

if __name__ == "__main__":
    from data_pipeline import load_daily_demand
    df = load_daily_demand()
    featured_df = build_features(df)
    print(featured_df.head())
