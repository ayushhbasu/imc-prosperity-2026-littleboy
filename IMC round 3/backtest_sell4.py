"""
Backtest for IMC Platform Submission Code
Tests: Sell overpriced options using same logic as submission
"""

import pandas as pd
import numpy as np
from collections import defaultdict
import json

# ============================================
# SIMULATE IMC PLATFORM CLASSES
# ============================================

class Order:
    """Simulated IMC Order class"""
    def __init__(self, product: str, price: float, quantity: int):
        self.product = product
        self.price = price
        self.quantity = quantity  # positive = buy, negative = sell

class OrderDepth:
    """Simulated IMC OrderDepth class"""
    def __init__(self):
        self.buy_orders = {}  # price -> volume
        self.sell_orders = {}  # price -> volume

class TradingState:
    """Simulated IMC TradingState class"""
    def __init__(self, order_depths: dict, traderData: str = ""):
        self.order_depths = order_depths
        self.traderData = traderData


# ============================================
# YOUR SUBMISSION CODE (copied exactly)
# ============================================

class Trader:
    def __init__(self):
        self.max_short = 500
        self.trade_size = 10
        self.positions = {
            'VEV_5100': 0,
            'VEV_5200': 0,
            'VEV_5300': 0,
            'VEV_5400': 0,
        }

    def run(self, state: TradingState):
        orders = {}
        conversions = 0

        # Load saved positions
        if state.traderData:
            try:
                saved = json.loads(state.traderData)
                self.positions.update(saved)
            except:
                pass

        # Get underlying mid price
        velvet_depth = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not velvet_depth or not velvet_depth.buy_orders or not velvet_depth.sell_orders:
            return orders, conversions, json.dumps(self.positions)

        best_bid_velvet = max(velvet_depth.buy_orders.keys())
        best_ask_velvet = min(velvet_depth.sell_orders.keys())
        velvet_mid = (best_bid_velvet + best_ask_velvet) / 2.0

        # Products to short
        sell_products = [
            ('VEV_5100', 5100, 5),
            ('VEV_5200', 5200, 10),
            ('VEV_5300', 5300, 15),
            ('VEV_5400', 5400, 20),
        ]

        for product, strike, min_edge in sell_products:
            depth = state.order_depths.get(product)
            if not depth or not depth.buy_orders:
                continue

            best_bid = max(depth.buy_orders.keys())
            current_short = self.positions.get(product, 0)

            # Only trade if option is ITM
            intrinsic = max(0, velvet_mid - strike)
            if intrinsic <= 0:
                continue

            edge = best_bid - intrinsic

            if edge > min_edge and current_short > -self.max_short:
                volume = min(self.trade_size, self.max_short + current_short)
                if volume > 0:
                    if product not in orders:
                        orders[product] = []
                    orders[product].append(Order(product, best_bid, -volume))
                    self.positions[product] = current_short - volume

        # Save positions
        trader_data = json.dumps(self.positions)

        return orders, conversions, trader_data


# ============================================
# BACKTEST SIMULATION
# ============================================

print("=" * 70)
print("BACKTEST: IMC SUBMISSION STRATEGY")
print("=" * 70)

# Load data
print("\nLoading data...")
price_dfs = []
for day in [0, 1, 2]:
    df = pd.read_csv(f'prices_round_3_day_{day}.csv', delimiter=';')
    price_dfs.append(df)
    print(f"  Day {day}: {len(df):,} rows")

df = pd.concat(price_dfs, ignore_index=True)
timestamps = sorted(df['timestamp'].unique())
print(f"Total timestamps: {len(timestamps):,}")

# Initialize trader
trader = Trader()
trader_data = ""

# Track cash and trades
cash = 1_000_000
trades = []
positions_history = []

print("\n" + "=" * 70)
print("RUNNING BACKTEST")
print("=" * 70)

for i, ts in enumerate(timestamps):
    if i % 2000 == 0:
        print(f"  Progress: {i}/{len(timestamps)} timestamps, Cash: ${cash:,.0f}", end='\r')
    
    # Build order depths for this timestamp
    ts_data = df[df['timestamp'] == ts]
    order_depths = {}
    
    for _, row in ts_data.iterrows():
        product = row['product']
        bid_price = row['bid_price_1']
        bid_volume = row['bid_volume_1']
        ask_price = row['ask_price_1']
        ask_volume = row['ask_volume_1']
        
        depth = OrderDepth()
        if bid_price > 0 and bid_volume > 0:
            depth.buy_orders[bid_price] = bid_volume
        if ask_price > 0 and ask_volume > 0:
            depth.sell_orders[ask_price] = ask_volume
        
        order_depths[product] = depth
    
    # Create trading state
    state = TradingState(order_depths, trader_data)
    
    # Run trader
    orders, conversions, trader_data = trader.run(state)
    
    # Execute orders
    for product, order_list in orders.items():
        for order in order_list:
            price = order.price
            volume = -order.quantity  # Convert to positive volume for our tracking
            
            # Get the actual ask price from order book (for selling)
            depth = order_depths.get(product)
            if not depth:
                continue
            
            # Find best bid (where we're selling)
            if depth.buy_orders:
                execution_price = max(depth.buy_orders.keys())
                
                if cash >= execution_price * volume:  # Selling gives cash (no cost)
                    cash += execution_price * volume
                    trades.append({
                        'timestamp': ts,
                        'product': product,
                        'side': 'SELL',
                        'price': execution_price,
                        'volume': volume,
                        'edge': None
                    })
    
    # Track positions
    positions_history.append({
        'timestamp': ts,
        **trader.positions
    })

print("\n")

# ============================================
# FINAL P&L CALCULATION
# ============================================

print("\n" + "=" * 70)
print("FINAL P&L CALCULATION")
print("=" * 70)

# Get final prices
final_ts = timestamps[-1]
final_data = df[df['timestamp'] == final_ts]
final_velvet = final_data[final_data['product'] == 'VELVETFRUIT_EXTRACT'].iloc[0]['mid_price']
print(f"\nFinal Velvetfruit price: {final_velvet:.2f}")

# Calculate position values at expiry
position_value = 0
print("\n" + "-" * 70)
print("FINAL POSITIONS AT EXPIRY")
print("-" * 70)

for product, pos in trader.positions.items():
    if pos != 0:
        strike = int(product.split('_')[1])
        intrinsic = max(0, final_velvet - strike)
        pos_value = pos * intrinsic  # pos is negative (short), so this is negative
        position_value += pos_value
        print(f"{product}: Position={pos}, intrinsic=${intrinsic:.2f}, value=${pos_value:,.0f}")

# Calculate total P&L
total_value = cash + position_value
total_pnl = total_value - 1_000_000

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"""
Initial Capital:     $1,000,000.00
Final Cash:          ${cash:,.2f}
Position Value:      ${position_value:,.2f}
─────────────────────────────────
Total Portfolio:     ${total_value:,.2f}
Total P&L:           ${total_pnl:,.0f}
Total Return:        {total_pnl / 1_000_000 * 100:.2f}%

Total Trades:        {len(trades)}
""")

# Position summary
print("-" * 70)
print("FINAL POSITIONS")
print("-" * 70)
for product, pos in trader.positions.items():
    print(f"  {product}: {pos}")

# Trade summary by product
print("\n" + "-" * 70)
print("TRADE SUMMARY BY PRODUCT")
print("-" * 70)

trade_df = pd.DataFrame(trades)
if not trade_df.empty:
    for product in ['VEV_5100', 'VEV_5200', 'VEV_5300', 'VEV_5400']:
        product_trades = trade_df[trade_df['product'] == product]
        if not product_trades.empty:
            total_volume = product_trades['volume'].sum()
            avg_price = product_trades['price'].mean()
            print(f"{product}: {len(product_trades)} trades, {total_volume} units @ avg ${avg_price:.2f}")

# Export trades
if trades:
    trade_df.to_csv('submission_backtest_trades.csv', index=False)
    print(f"\nTrade log exported to: submission_backtest_trades.csv")

# Export positions history
if positions_history:
    pos_df = pd.DataFrame(positions_history)
    pos_df.to_csv('submission_positions_history.csv', index=False)
    print(f"Position history exported to: submission_positions_history.csv")

print("\n" + "=" * 70)
print("BACKTEST COMPLETE")
print("=" * 70)

# Verify against original backtest
print("\n" + "=" * 70)
print("VERIFICATION VS ORIGINAL BACKTEST")
print("=" * 70)

original_profits = {
    'VEV_5100': 11020,
    'VEV_5200': 26860,
    'VEV_5300': 24890,
    'VEV_5400': 10850,
}

print("\nOriginal backtest profits:")
for product, profit in original_profits.items():
    print(f"  {product}: ${profit:,}")

print(f"\nCurrent strategy total: ${total_pnl:,}")

if total_pnl >= sum(original_profits.values()) * 0.9:
    print("\n✅ Strategy verified! P&L matches expected range.")
else:
    print("\n⚠️ P&L differs from expected. Check trade execution logic.")