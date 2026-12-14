"""
Round 3 - CORRECTED Backtest with Hedge
Sell overpriced options: VEV_5000-5400
"""

import pandas as pd
import numpy as np
from collections import defaultdict

print("=" * 70)
print("ROUND 3 BACKTEST - CORRECTED")
print("=" * 70)

# Load data
print("\nLoading data...")
price_dfs = []
for day in [0, 1, 2]:
    df = pd.read_csv(f'prices_round_3_day_{day}.csv', delimiter=';')
    price_dfs.append(df)
df = pd.concat(price_dfs, ignore_index=True)
timestamps = sorted(df['timestamp'].unique())
print(f"Total timestamps: {len(timestamps):,}")

# Strategy parameters
MAX_SHORT = 500
TRADE_SIZE = 10

# Track everything
short_positions = {}
hydrogel_position = 0
cash = 1_000_000
trades = []

# Track average sell prices
avg_sell_prices = {}

print("\n" + "=" * 70)
print("RUNNING BACKTEST")
print("=" * 70)

for i, ts in enumerate(timestamps):
    if i % 2000 == 0:
        print(f"  Progress: {i}/{len(timestamps)}", end='\r')
    
    ts_data = df[df['timestamp'] == ts]
    
    # Get Velvetfruit price
    velvet_row = ts_data[ts_data['product'] == 'VELVETFRUIT_EXTRACT']
    if len(velvet_row) == 0:
        continue
    velvet_price = velvet_row.iloc[0]['mid_price']
    
    # Get Hydrogel prices
    hydrogel_row = ts_data[ts_data['product'] == 'HYDROGEL_PACK']
    hydrogel_ask = hydrogel_row.iloc[0]['ask_price_1'] if len(hydrogel_row) > 0 else 0
    hydrogel_bid = hydrogel_row.iloc[0]['bid_price_1'] if len(hydrogel_row) > 0 else 0
    hydrogel_mid = hydrogel_row.iloc[0]['mid_price'] if len(hydrogel_row) > 0 else 0
    
    # Products to trade
    for product in ['VEV_5000', 'VEV_5100', 'VEV_5200', 'VEV_5300', 'VEV_5400']:
        strike = int(product.split('_')[1])
        row = ts_data[ts_data['product'] == product]
        if len(row) == 0:
            continue
        
        bid = row.iloc[0]['bid_price_1']
        
        if bid == 0:
            continue
        
        intrinsic = max(0, velvet_price - strike)
        edge = bid - intrinsic
        
        current_short = short_positions.get(product, 0)
        
        # SELL if edge > threshold and not at max position
        min_edge = 5 if product == 'VEV_5000' else 10 if product == 'VEV_5100' else 15
        if edge > min_edge and current_short > -MAX_SHORT:
            volume = min(TRADE_SIZE, MAX_SHORT + current_short)
            if volume > 0:
                cash += bid * volume
                short_positions[product] = current_short - volume
                trades.append({
                    'ts': ts, 'product': product, 'action': 'SELL',
                    'price': bid, 'volume': volume, 'edge': edge
                })

print("\n" + "=" * 70)
print("CALCULATING FINAL P&L")
print("=" * 70)

# Get final prices
final_ts = timestamps[-1]
final_data = df[df['timestamp'] == final_ts]
final_velvet = final_data[final_data['product'] == 'VELVETFRUIT_EXTRACT'].iloc[0]['mid_price']
final_hydrogel = final_data[final_data['product'] == 'HYDROGEL_PACK'].iloc[0]['mid_price']

print(f"\nFinal Velvetfruit: {final_velvet:.2f}")
print(f"Final Hydrogel: {final_hydrogel:.2f}")

# Calculate option profits
option_profit = 0
print("\n" + "-" * 70)
print("OPTION PROFITS")
print("-" * 70)

for product, position in short_positions.items():
    if position < 0:
        strike = int(product.split('_')[1])
        final_intrinsic = max(0, final_velvet - strike)
        volume_sold = -position
        
        # Calculate average sell price
        product_trades = [t for t in trades if t['product'] == product and t['action'] == 'SELL']
        total_sold_value = sum(t['price'] * t['volume'] for t in product_trades)
        avg_sell = total_sold_value / volume_sold if volume_sold > 0 else 0
        
        profit = (avg_sell - final_intrinsic) * volume_sold
        option_profit += profit
        
        print(f"{product}: Sold {volume_sold} @ avg {avg_sell:.1f}, expired at {final_intrinsic:.1f} → ${profit:,.0f}")

# Hedge with Hydrogel (simplified)
hedge_profit = 0
total_short = sum(-p for p in short_positions.values() if p < 0)
hedge_volume = total_short // 10

if hedge_volume > 0:
    # Simulate buying Hydrogel at average price and selling at final
    hedge_trades = []
    hedge_cash = 0
    
    for ts in timestamps[::100]:  # Sample to estimate average buy price
        ts_data = df[df['timestamp'] == ts]
        hydrogel_row = ts_data[ts_data['product'] == 'HYDROGEL_PACK']
        if len(hydrogel_row) > 0 and hedge_cash < hedge_volume * final_hydrogel:
            buy_price = hydrogel_row.iloc[0]['ask_price_1']
            if buy_price > 0:
                hedge_cash += buy_price
                hedge_trades.append(buy_price)
    
    if hedge_trades:
        avg_buy = sum(hedge_trades) / len(hedge_trades)
        hedge_profit = hedge_volume * (final_hydrogel - avg_buy)
        print(f"\nHYDROGEL: Bought {hedge_volume} @ avg {avg_buy:.0f}, sold at {final_hydrogel:.0f} → ${hedge_profit:,.0f}")

# Final summary
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

total_profit = (cash - 1_000_000) + option_profit + hedge_profit

print(f"""
Initial Capital:     $1,000,000
Final Cash:          ${cash:,.0f}
Option Profit:       ${option_profit:,.0f}
Hedge P&L:           ${hedge_profit:,.0f}
─────────────────────────────────
Total P&L:           ${total_profit:,.0f}
Total Return:        {total_profit / 1_000_000 * 100:.2f}%
""")

print("=" * 70)