import os
import pandas as pd
from pymongo import MongoClient
from dotenv import load_dotenv

# Load env from parent directory
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env.local'))

MONGODB_URI = os.getenv("MONGODB_URI")

def get_db_connection():
    if not MONGODB_URI:
        raise ValueError("MONGODB_URI is not set in .env.local")
    client = MongoClient(MONGODB_URI)
    db = client.get_database() # Uses default db from URI
    return client, db

def load_daily_demand():
    """
    Loads all orders from MongoDB, expands items, and aggregates demand (quantity) 
    at a daily level per product. Returns a DataFrame with a continuous date range.
    """
    print("Connecting to MongoDB...")
    client, db = get_db_connection()
    
    print("Fetching orders...")
    # Fetch orders with status not cancelled
    orders_cursor = db.orders.find({"status": {"$ne": "cancelled"}}, {"createdAt": 1, "items": 1})
    
    records = []
    for order in orders_cursor:
        order_date = pd.to_datetime(order.get("createdAt")).normalize()
        items = order.get("items", [])
        for item in items:
            records.append({
                "date": order_date,
                "product_id": str(item.get("productId")),
                "quantity": item.get("quantity", 1)
            })
            
    client.close()
    
    if not records:
        print("No order records found.")
        return pd.DataFrame()
        
    df = pd.DataFrame(records)
    
    print(f"Loaded {len(df)} raw order line items.")
    
    # Aggregate by date and product_id
    daily_demand = df.groupby(['product_id', 'date'])['quantity'].sum().reset_index()
    
    # Create a continuous date range for the past 730 days to ensure 0-demand days are represented
    end_date = daily_demand['date'].max()
    start_date = daily_demand['date'].min()
    
    print(f"Date range: {start_date.date()} to {end_date.date()}")
    
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Get all unique products
    product_ids = daily_demand['product_id'].unique()
    
    # Create a multi-index of all products x all dates
    multi_index = pd.MultiIndex.from_product([product_ids, date_range], names=['product_id', 'date'])
    
    # Reindex the grouped data
    daily_demand = daily_demand.set_index(['product_id', 'date'])
    daily_demand = daily_demand.reindex(multi_index, fill_value=0).reset_index()
    
    print(f"Data pipeline complete. Generated {len(daily_demand)} daily product records.")
    return daily_demand

if __name__ == "__main__":
    df = load_daily_demand()
    print(df.head())
