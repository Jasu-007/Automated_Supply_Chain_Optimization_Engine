import pandas as pd
import numpy as np
from scipy.stats import norm

def generate_sku_data(num_skus=1000, random_seed=42):
    """Generates synthetic supply chain data handling extreme edge cases."""
    np.random.seed(random_seed)
    
    data = {
        'sku_id': [f"SKU_{i:04d}" for i in range(num_skus)],
        'unit_cost': np.random.uniform(5, 500, num_skus),
        # Demand: Some fast movers, some slow movers (including 0 to test edge cases)
        'avg_daily_demand': np.random.lognormal(mean=2, sigma=1, size=num_skus).round(),
        # Variance: Highly erratic items vs stable items
        'demand_std_dev': np.random.uniform(0.1, 0.5, num_skus), 
        # Lead time: 1 day to 90 days (international shipping)
        'lead_time_days': np.random.randint(1, 91, num_skus),
        # Order cost: Fixed administrative/shipping cost per order
        'order_cost': np.random.uniform(10, 100, num_skus)
    }
    
    df = pd.DataFrame(data)
    
    # Scale std_dev by the mean to make it realistic
    df['demand_std_dev'] = (df['avg_daily_demand'] * df['demand_std_dev']).round(2)
    
    # Edge Case Handling: Ensure no negative or purely zero values break the math
    df['avg_daily_demand'] = df['avg_daily_demand'].clip(lower=0.1)
    
    return df

def optimize_inventory(df, holding_cost_pct=0.20, service_level=0.95):
    """
    Calculates EOQ, Safety Stock, and Reorder Point.
    holding_cost_pct: Annual cost to hold inventory (insurance, space, opportunity cost).
    service_level: Probability of NOT stocking out during lead time.
    """
    df = df.copy()
    
    # 1. Economic Order Quantity (EOQ)
    # Formula: sqrt((2 * Annual_Demand * Order_Cost) / Annual_Holding_Cost)
    annual_demand = df['avg_daily_demand'] * 365
    annual_holding_cost = df['unit_cost'] * holding_cost_pct
    
    df['eoq'] = np.sqrt((2 * annual_demand * df['order_cost']) / annual_holding_cost)
    df['eoq'] = np.ceil(df['eoq']) # Can't order fraction of a unit
    
    # 2. Safety Stock
    # Formula: Z-score * sqrt(Lead_Time) * StdDev_of_Demand
    z_score = norm.ppf(service_level)
    df['safety_stock'] = z_score * np.sqrt(df['lead_time_days']) * df['demand_std_dev']
    df['safety_stock'] = np.ceil(df['safety_stock'])
    
    # 3. Reorder Point (ROP)
    # Formula: (Lead Time Demand) + Safety Stock
    df['reorder_point'] = (df['avg_daily_demand'] * df['lead_time_days']) + df['safety_stock']
    df['reorder_point'] = np.ceil(df['reorder_point'])
    
    # 4. Financial Impact Analysis (Naive vs Optimized)
    # Assume Naive policy is ordering 60 days of stock at once with 30 days of safety stock
    df['naive_cycle_stock'] = df['avg_daily_demand'] * 60
    df['naive_safety_stock'] = df['avg_daily_demand'] * 30
    df['naive_total_capital'] = (df['naive_cycle_stock'] + df['naive_safety_stock']) * df['unit_cost']
    
    # Optimized capital tied up
    df['optimized_total_capital'] = (df['eoq'] + df['safety_stock']) * df['unit_cost']
    
    df['capital_released'] = df['naive_total_capital'] - df['optimized_total_capital']
    
    return df

if __name__ == "__main__":
    print("Initializing Supply Chain Data...")
    raw_df = generate_sku_data(num_skus=1000)
    
    print("Running Optimization Engine...")
    optimized_df = optimize_inventory(raw_df, holding_cost_pct=0.20, service_level=0.95)
    
    total_capital_saved = optimized_df['capital_released'].sum()
    print(f"\nOptimization Complete.")
    print(f"Total Working Capital Released: ${total_capital_saved:,.2f}")
    
    print("\nSample SKU Metrics (Top 5 Savers):")
    top_savers = optimized_df.sort_values('capital_released', ascending=False).head(5)
    print(top_savers[['sku_id', 'avg_daily_demand', 'eoq', 'safety_stock', 'reorder_point', 'capital_released']].to_string(index=False))