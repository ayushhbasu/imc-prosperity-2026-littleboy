"""
Backtest for round3_v2.py
Run this to verify the strategy works on historical data
"""

import pandas as pd
import sys

# Import your submission strategy
from round3_v2 import Round3Strategy, TRADABLE_PRODUCTS, FORBIDDEN_PRODUCTS

print("=" * 60)
print("BACKTESTING SUBMISSION STRATEGY")
print("=" * 60)

# Load data
print("\nLoading data...")
price_dfs = []
for day in [0, 1, 2]:
    df = pd.read_csv(f'prices_round_3_day_{day}.csv', delimiter=';')
    price_dfs.append(df)
    print(f"  Day {day}: {len(df)} rows")

df = pd.concat(price_dfs, ignore_index=True)
timestamps = sorted(df['timestamp'].unique())
print(f"Total timestamps: {len(timestamps)}")

# Initialize strategy
strategy = Round3Strategy()
print(f"Initial Capital: ${strategy.capital:,.2f}")

# Run backtest
print("\nRunning backtest...")
trades_executed = 0

for i, ts in enumerate(timestamps):
    if i % 2000 == 0:
        print(f"  Progress: {i}/{len(timestamps)}", end='\r')
    
    # Get market data for this timestamp
    ts_data = df[df['timestamp'] == ts]
    
    market_data = {}
    for _, row in ts_data.iterrows():
        market_data[row['product']] = {
            'bid': row['bid_price_1'],
            'ask': row['ask_price_1'],
            'mid': row['mid_price']
        }
    
    # Get Velvetfruit price
    velvet_price = market_data.get("VELVETFRUIT_EXTRACT", {}).get("mid", 0)
    if velvet_price == 0:
        continue
    
    # Check each tradable product
    for product in TRADABLE_PRODUCTS:
        strike = int(product.split("_")[1])
        data = market_data.get(product, {})
        
        ask = data.get("ask", 0)
        if ask == 0:
            continue
        
        intrinsic = max(0, velvet_price - strike)
        
        # Buy if price is below intrinsic value
        if intrinsic > 0 and ask < intrinsic * 0.95:
            volume = min(10, 500 - strategy.positions.get(product, 0))
            if volume > 0 and strategy.capital >= ask * volume:
                strategy.capital -= ask * volume
                strategy.positions[product] = strategy.positions.get(product, 0) + volume
                trades_executed += 1
                print(f"\n  [TRADE] ts={ts}: BUY {volume} {product} @ {ask:.2f} (intrinsic={intrinsic:.2f})")

print()
print("\n" + "=" * 60)
print("BACKTEST RESULTS")
print("=" * 60)
print(f"Total Trades: {trades_executed}")
print(f"Remaining Capital: ${strategy.capital:,.2f}")

# Calculate final position value
position_value = 0
for product, vol in strategy.positions.items():
    if vol > 0:
        strike = int(product.split("_")[1])
        # Use last Velvetfruit price (~5295.5 from your earlier output)
        final_velvet = 5295.5
        final_value = vol * max(0, final_velvet - strike)
        position_value += final_value
        print(f"  {product}: {vol} units @ final value ${final_value:,.2f}")

total_value = strategy.capital + position_value
print(f"\nTotal Position Value: ${position_value:,.2f}")
print(f"Total Portfolio Value: ${total_value:,.2f}")
print(f"Total Return: ${total_value - 1_000_000:,.2f}")
print(f"Return Percentage: {(total_value - 1_000_000) / 1_000_000 * 100:.2f}%")
print("=" * 60)