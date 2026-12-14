"""
Find hidden alpha in Round 3 data
"""

import pandas as pd
import numpy as np

print("Loading data...")

# Load just one day first (fast)
df = pd.read_csv('prices_round_3_day_0.csv', delimiter=';')
print(f"Loaded {len(df)} rows from day 0")

# Get unique timestamps (sample every 100th for speed)
timestamps = sorted(df['timestamp'].unique())[::100]
print(f"Analyzing {len(timestamps)} timestamps (sampled)")

print("\n" + "=" * 60)
print("SCANNING FOR MISPRICINGS")
print("=" * 60)

found_opportunities = []

for ts in timestamps:
    ts_data = df[df['timestamp'] == ts]
    
    # Get Velvetfruit price
    velvet_row = ts_data[ts_data['product'] == 'VELVETFRUIT_EXTRACT']
    if len(velvet_row) == 0:
        continue
    
    velvet_price = velvet_row.iloc[0]['mid_price']
    
    # Check each VEV option
    for strike in [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500]:
        product = f'VEV_{strike}'
        vev_row = ts_data[ts_data['product'] == product]
        
        if len(vev_row) == 0:
            continue
        
        ask = vev_row.iloc[0]['ask_price_1']
        bid = vev_row.iloc[0]['bid_price_1']
        mid = vev_row.iloc[0]['mid_price']
        
        intrinsic = max(0, velvet_price - strike)
        
        # Look for ask below intrinsic (buy opportunity)
        if intrinsic > 0 and ask < intrinsic:
            found_opportunities.append({
                'timestamp': ts,
                'product': product,
                'strike': strike,
                'velvet': velvet_price,
                'intrinsic': intrinsic,
                'ask': ask,
                'edge': intrinsic - ask,
                'type': 'BUY (below intrinsic)'
            })
        
        # Look for bid above intrinsic (sell opportunity)
        if intrinsic > 0 and bid > intrinsic:
            found_opportunities.append({
                'timestamp': ts,
                'product': product,
                'strike': strike,
                'velvet': velvet_price,
                'intrinsic': intrinsic,
                'bid': bid,
                'edge': bid - intrinsic,
                'type': 'SELL (above intrinsic)'
            })

print(f"\nFound {len(found_opportunities)} mispricing opportunities")

if found_opportunities:
    print("\n" + "=" * 60)
    print("TOP 10 OPPORTUNITIES")
    print("=" * 60)
    
    df_opps = pd.DataFrame(found_opportunities)
    df_opps = df_opps.sort_values('edge', ascending=False)
    
    print(df_opps.head(10).to_string())
    
    print("\n" + "=" * 60)
    print("SUMMARY BY PRODUCT")
    print("=" * 60)
    print(df_opps.groupby('product').agg({
        'edge': ['count', 'mean', 'max']
    }))
else:
    print("\n❌ No mispricings found in day 0")
    print("   Options are priced fairly (ask > intrinsic everywhere)")
    
    # Show sample of current prices
    print("\n" + "=" * 60)
    print("SAMPLE OF CURRENT PRICES (Timestamp 0)")
    print("=" * 60)
    
    ts0 = df[df['timestamp'] == 0]
    velvet = ts0[ts0['product'] == 'VELVETFRUIT_EXTRACT'].iloc[0]['mid_price']
    print(f"Velvetfruit price: {velvet}")
    print()
    
    for strike in [4000, 4500, 5000, 5100, 5200]:
        product = f'VEV_{strike}'
        row = ts0[ts0['product'] == product]
        if len(row) > 0:
            ask = row.iloc[0]['ask_price_1']
            intrinsic = max(0, velvet - strike)
            print(f"{product}: ask={ask:.0f}, intrinsic={intrinsic:.0f}, diff={ask - intrinsic:.0f}")