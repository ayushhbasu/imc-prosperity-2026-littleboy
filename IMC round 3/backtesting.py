"""
Round 3 Backtest - Simplified
"""
import pandas as pd
import numpy as np

# ============================================
# LOAD DATA
# ============================================

print("Loading data...")

# Load price files
price_dfs = []
for day in [0, 1, 2]:
    df = pd.read_csv(f'prices_round_3_day_{day}.csv', delimiter=';')
    df['day'] = day
    price_dfs.append(df)
    print(f"  Day {day} prices: {len(df)} rows")

price_data = pd.concat(price_dfs, ignore_index=True)
print(f"Total price rows: {len(price_data)}")

# Load trade files
trade_dfs = []
for day in [0, 1, 2]:
    df = pd.read_csv(f'trades_round_3_day_{day}.csv', delimiter=';')
    trade_dfs.append(df)
    print(f"  Day {day} trades: {len(df)} rows")

trade_data = pd.concat(trade_dfs, ignore_index=True)
print(f"Total trade rows: {len(trade_data)}")
print()

# ============================================
# ANALYZE FREE OPTIONS
# ============================================

print("=" * 60)
print("ANALYZING FREE OPTIONS (ASK <= 1)")
print("=" * 60)

free_options = price_data[
    (price_data['product'].isin(['VEV_6000', 'VEV_6500'])) &
    (price_data['ask_price_1'] <= 1) &
    (price_data['ask_price_1'] > 0)
]

print(f"\nFound {len(free_options)} opportunities to buy free options")
print("\nFirst 10 opportunities:")
print(free_options[['timestamp', 'product', 'ask_price_1', 'ask_volume_1']].head(10))

# Group by product to see totals
print("\nSummary by product:")
print(free_options.groupby('product').agg({
    'ask_volume_1': 'sum',
    'timestamp': 'count'
}).rename(columns={'ask_volume_1': 'total_volume', 'timestamp': 'num_opportunities'}))

# ============================================
# ANALYZE VEV_4000 vs VEV_4500 ARBITRAGE
# ============================================

print("\n" + "=" * 60)
print("ANALYZING VEV_4000 vs VEV_4500 ARBITRAGE")
print("=" * 60)

# Get all timestamps
timestamps = sorted(price_data['timestamp'].unique())
print(f"Total timestamps: {len(timestamps)}")

mispricing_detected = []

for ts in timestamps[:5000]:  # Check first 5000 timestamps for speed
    # Get VEV prices at this timestamp
    vev_4000 = price_data[(price_data['timestamp'] == ts) & (price_data['product'] == 'VEV_4000')]
    vev_4500 = price_data[(price_data['timestamp'] == ts) & (price_data['product'] == 'VEV_4500')]
    velvet = price_data[(price_data['timestamp'] == ts) & (price_data['product'] == 'VELVETFRUIT_EXTRACT')]
    
    if len(vev_4000) == 0 or len(vev_4500) == 0 or len(velvet) == 0:
        continue
    
    price_4000 = vev_4000.iloc[0]['mid_price']
    price_4500 = vev_4500.iloc[0]['mid_price']
    velvet_price = velvet.iloc[0]['mid_price']
    
    # Calculate intrinsic values
    intrinsic_4000 = max(0, velvet_price - 4000)
    intrinsic_4500 = max(0, velvet_price - 4500)
    
    # Expected difference
    expected_diff = intrinsic_4000 - intrinsic_4500
    
    if expected_diff > 0:
        actual_diff = price_4000 - price_4500
        ratio = actual_diff / expected_diff
        
        # If ratio is too low, VEV_4500 is undervalued
        if ratio < 0.7:
            mispricing_detected.append({
                'timestamp': ts,
                'velvet_price': velvet_price,
                'vev_4000': price_4000,
                'vev_4500': price_4500,
                'intrinsic_4000': intrinsic_4000,
                'intrinsic_4500': intrinsic_4500,
                'expected_diff': expected_diff,
                'actual_diff': actual_diff,
                'ratio': ratio,
                'opportunity': 'BUY VEV_4500, SELL VEV_4000'
            })

print(f"\nFound {len(mispricing_detected)} mispricing opportunities in first 5000 timestamps")

if mispricing_detected:
    print("\nSample mispricing opportunities:")
    df_opps = pd.DataFrame(mispricing_detected)
    print(df_opps.head(10).to_string())
    
    # Best opportunity
    best = df_opps.loc[df_opps['ratio'].idxmin()]
    print(f"\nBEST OPPORTUNITY:")
    print(f"  Timestamp: {best['timestamp']}")
    print(f"  Velvetfruit: {best['velvet_price']}")
    print(f"  VEV_4000: {best['vev_4000']} (intrinsic: {best['intrinsic_4000']})")
    print(f"  VEV_4500: {best['vev_4500']} (intrinsic: {best['intrinsic_4500']})")
    print(f"  Expected diff: {best['expected_diff']:.2f}, Actual diff: {best['actual_diff']:.2f}")
    print(f"  Ratio: {best['ratio']:.2f}")
    print(f"  Action: {best['opportunity']}")

# ============================================
# SIMULATE SIMPLE TRADING STRATEGY
# ============================================

print("\n" + "=" * 60)
print("SIMULATING TRADING STRATEGY")
print("=" * 60)

capital = 1_000_000
positions = {'VEV_6000': 0, 'VEV_6500': 0, 'VEV_4000': 0, 'VEV_4500': 0}
trades = []

# Track when we last bought to avoid excessive trading
last_buy_time = {'VEV_6000': -10000, 'VEV_6500': -10000}

for i, ts in enumerate(timestamps):
    if i % 2000 == 0:
        print(f"Processing timestamp {i}/{len(timestamps)}...", end='\r')
    
    # Get data for this timestamp
    ts_data = price_data[price_data['timestamp'] == ts]
    
    # 1. Buy free options (VEV_6000, VEV_6500)
    for product in ['VEV_6000', 'VEV_6500']:
        # Only buy every 1000 timestamps to avoid over-trading
        if ts - last_buy_time[product] < 1000:
            continue
        if positions[product] > 500:  # Max 500 units
            continue
            
        row = ts_data[ts_data['product'] == product]
        if len(row) > 0:
            ask_price = row.iloc[0]['ask_price_1']
            ask_volume = row.iloc[0]['ask_volume_1']
            if ask_price <= 1 and ask_volume > 0:
                volume = min(ask_volume, 10, 500 - positions[product])
                if volume > 0 and capital >= ask_price * volume:
                    capital -= ask_price * volume
                    positions[product] += volume
                    trades.append({
                        'timestamp': ts,
                        'product': product,
                        'side': 'BUY',
                        'price': ask_price,
                        'volume': volume,
                        'cost': ask_price * volume
                    })
                    last_buy_time[product] = ts
    
    # 2. VEV_4000/4500 arbitrage
    vev_4000_row = ts_data[ts_data['product'] == 'VEV_4000']
    vev_4500_row = ts_data[ts_data['product'] == 'VEV_4500']
    velvet_row = ts_data[ts_data['product'] == 'VELVETFRUIT_EXTRACT']
    
    if len(vev_4000_row) > 0 and len(vev_4500_row) > 0 and len(velvet_row) > 0:
        price_4000 = vev_4000_row.iloc[0]['mid_price']
        price_4500 = vev_4500_row.iloc[0]['mid_price']
        velvet_price = velvet_row.iloc[0]['mid_price']
        
        intrinsic_4000 = max(0, velvet_price - 4000)
        intrinsic_4500 = max(0, velvet_price - 4500)
        
        if intrinsic_4000 - intrinsic_4500 > 0:
            actual_diff = price_4000 - price_4500
            expected_diff = intrinsic_4000 - intrinsic_4500
            ratio = actual_diff / expected_diff
            
            # Buy VEV_4500 if undervalued (ratio < 0.7)
            if ratio < 0.7 and capital >= price_4500 * 5:
                volume = 5
                capital -= price_4500 * volume
                positions['VEV_4500'] += volume
                trades.append({
                    'timestamp': ts,
                    'product': 'VEV_4500',
                    'side': 'BUY',
                    'price': price_4500,
                    'volume': volume,
                    'cost': price_4500 * volume
                })

print()
print("\n" + "=" * 60)
print("BACKTEST RESULTS")
print("=" * 60)

print(f"\nTotal Trades: {len(trades)}")
print(f"Remaining Capital: ${capital:,.2f}")

# Calculate position values
position_value = 0
for product, vol in positions.items():
    if vol > 0:
        # Get last price
        last_row = price_data[price_data['product'] == product].iloc[-1] if len(price_data[price_data['product'] == product]) > 0 else None
        if last_row is not None:
            last_price = last_row['mid_price']
            value = vol * last_price
            position_value += value
            print(f"  {product}: {vol} units @ last price {last_price:.2f} = ${value:,.2f}")

print(f"\nTotal Position Value: ${position_value:,.2f}")
print(f"Total Portfolio Value: ${capital + position_value:,.2f}")
print(f"Total Return: ${(capital + position_value) - 1_000_000:,.2f}")
print(f"Return Percentage: {((capital + position_value) - 1_000_000) / 1_000_000 * 100:.2f}%")

# Export trade log
if trades:
    trade_df = pd.DataFrame(trades)
    trade_df.to_csv('backtest_trades.csv', index=False)
    print(f"\nTrade log exported to backtest_trades.csv")
    
    # Show sample trades
    print("\nFirst 10 trades:")
    print(trade_df.head(10).to_string())

print("\n" + "=" * 60)
print("BACKTEST COMPLETE")
print("=" * 60)