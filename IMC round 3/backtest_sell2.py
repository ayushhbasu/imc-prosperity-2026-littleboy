"""
Backtest for Round 3 Final Submission Strategy
Tests: Sell overpriced options (VEV_5100, 5200, 5300, 5400)
"""

import pandas as pd
import numpy as np
from collections import defaultdict

print("=" * 70)
print("BACKTEST: ROUND 3 FINAL SUBMISSION STRATEGY")
print("=" * 70)

# ============================================
# LOAD DATA
# ============================================

print("\nLoading data...")

price_dfs = []
for day in [0, 1, 2]:
    df = pd.read_csv(f'prices_round_3_day_{day}.csv', delimiter=';')
    price_dfs.append(df)
    print(f"  Day {day}: {len(df):,} rows")

df = pd.concat(price_dfs, ignore_index=True)
timestamps = sorted(df['timestamp'].unique())
print(f"Total timestamps: {len(timestamps):,}")

# ============================================
# STRATEGY PARAMETERS (Same as submission)
# ============================================

MAX_SHORT = 500
TRADE_SIZE = 10

# Products to sell with their thresholds
SELL_PRODUCTS = {
    'VEV_5100': {'strike': 5100, 'min_edge': 5},
    'VEV_5200': {'strike': 5200, 'min_edge': 10},
    'VEV_5300': {'strike': 5300, 'min_edge': 15},
    'VEV_5400': {'strike': 5400, 'min_edge': 20},
}

# ============================================
# RUN BACKTEST
# ============================================

print("\n" + "=" * 70)
print("RUNNING BACKTEST")
print("=" * 70)

# Track positions and trades
positions = defaultdict(int)  # negative = short
trades = []
cash = 1_000_000

for i, ts in enumerate(timestamps):
    if i % 2000 == 0:
        print(f"  Progress: {i}/{len(timestamps)} timestamps, Cash: ${cash:,.0f}", end='\r')
    
    ts_data = df[df['timestamp'] == ts]
    
    # Get Velvetfruit price
    velvet_row = ts_data[ts_data['product'] == 'VELVETFRUIT_EXTRACT']
    if len(velvet_row) == 0:
        continue
    velvet_price = velvet_row.iloc[0]['mid_price']
    
    # Check each product
    for product, config in SELL_PRODUCTS.items():
        strike = config['strike']
        min_edge = config['min_edge']
        
        row = ts_data[ts_data['product'] == product]
        if len(row) == 0:
            continue
        
        bid = row.iloc[0]['bid_price_1']
        if bid == 0:
            continue
        
        # Calculate intrinsic value and edge
        intrinsic = max(0, velvet_price - strike)
        edge = bid - intrinsic
        
        current_short = positions[product]
        
        # Sell if overpriced and not at max position
        if edge > min_edge and current_short > -MAX_SHORT:
            volume = min(TRADE_SIZE, MAX_SHORT + current_short)
            if volume > 0:
                cash += bid * volume
                positions[product] = current_short - volume
                trades.append({
                    'timestamp': ts,
                    'product': product,
                    'strike': strike,
                    'action': 'SELL',
                    'price': bid,
                    'volume': volume,
                    'edge': edge,
                    'velvet_price': velvet_price,
                    'intrinsic': intrinsic
                })

print("\n")  # New line after progress

# ============================================
# CALCULATE FINAL P&L
# ============================================

print("\n" + "=" * 70)
print("CALCULATING FINAL P&L")
print("=" * 70)

# Get final timestamp data
final_ts = timestamps[-1]
final_data = df[df['timestamp'] == final_ts]
final_velvet = final_data[final_data['product'] == 'VELVETFRUIT_EXTRACT'].iloc[0]['mid_price']
print(f"\nFinal Velvetfruit price: {final_velvet:.2f}")

# Calculate option profits
print("\n" + "-" * 70)
print("OPTION PROFITS BY PRODUCT")
print("-" * 70)

total_option_profit = 0
total_volume_sold = 0

for product, config in SELL_PRODUCTS.items():
    strike = config['strike']
    final_intrinsic = max(0, final_velvet - strike)
    
    position = positions[product]
    
    if position < 0:
        volume_sold = -position
        total_volume_sold += volume_sold
        
        # Calculate average sell price
        product_trades = [t for t in trades if t['product'] == product]
        if product_trades:
            total_value = sum(t['price'] * t['volume'] for t in product_trades)
            avg_sell = total_value / volume_sold
            
            profit = (avg_sell - final_intrinsic) * volume_sold
            total_option_profit += profit
            
            print(f"{product}:")
            print(f"  Sold: {volume_sold} units @ avg ${avg_sell:.2f}")
            print(f"  Expiry intrinsic: ${final_intrinsic:.2f}")
            print(f"  Profit: ${profit:,.0f}")
            print()

# ============================================
# TRADE STATISTICS
# ============================================

print("-" * 70)
print("TRADE STATISTICS")
print("-" * 70)

# Group trades by product
for product in SELL_PRODUCTS.keys():
    product_trades = [t for t in trades if t['product'] == product]
    if product_trades:
        avg_edge = np.mean([t['edge'] for t in product_trades])
        avg_price = np.mean([t['price'] for t in product_trades])
        print(f"{product}: {len(product_trades)} trades, avg price=${avg_price:.1f}, avg edge=${avg_edge:.1f}")

print(f"\nTotal trades executed: {len(trades)}")

# ============================================
# FINAL SUMMARY
# ============================================

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

# Calculate final portfolio value
final_cash = cash
total_portfolio_value = final_cash

print(f"""
Initial Capital:     $1,000,000.00
Final Cash:          ${final_cash:,.2f}
Option Profit:       ${total_option_profit:,.0f}
─────────────────────────────────
Total Portfolio:     ${final_cash:,.2f}
Total P&L:           ${final_cash - 1_000_000:,.0f}
Total Return:        {(final_cash - 1_000_000) / 1_000_000 * 100:.2f}%
""")

# ============================================
# EXPORT RESULTS
# ============================================

# Export trade log
if trades:
    trade_df = pd.DataFrame(trades)
    trade_df.to_csv('submission_backtest_trades.csv', index=False)
    print(f"\nTrade log exported to: submission_backtest_trades.csv")
    print(f"  ({len(trades)} trades)")

# Export position summary
position_summary = []
for product, config in SELL_PRODUCTS.items():
    position = positions[product]
    if position != 0:
        position_summary.append({
            'product': product,
            'strike': config['strike'],
            'position': position,
            'volume_sold': -position if position < 0 else 0
        })

if position_summary:
    pos_df = pd.DataFrame(position_summary)
    pos_df.to_csv('submission_final_positions.csv', index=False)
    print(f"Final positions exported to: submission_final_positions.csv")

print("\n" + "=" * 70)
print("BACKTEST COMPLETE")
print("=" * 70)

# ============================================
# VERIFICATION AGAINST ORIGINAL BACKTEST
# ============================================

print("\n" + "=" * 70)
print("VERIFICATION")
print("=" * 70)

# Compare with original backtest results
original_results = {
    'VEV_5100': 11020,
    'VEV_5200': 26860,
    'VEV_5300': 24890,
    'VEV_5400': 10760,
}

print("\nComparing with original backtest:")
for product, original_profit in original_results.items():
    product_trades = [t for t in trades if t['product'] == product]
    if product_trades:
        volume = sum(t['volume'] for t in product_trades)
        # Rough estimate - actual profit calculation above is more accurate
        print(f"  {product}: Original ~${original_profit:,}, Volume: {volume} units")