"""
Round 4 Backtest - CSV Only (No Observations Needed)
Trades based on order book imbalances and momentum
"""

import pandas as pd
import numpy as np
import math
from collections import defaultdict
from typing import Dict, List, Tuple

print("=" * 70)
print("ROUND 4 BACKTEST - CSV ONLY")
print("=" * 70)

# ============================================
# LOAD DATA
# ============================================

print("\nLoading price data...")
price_dfs = []
for day in [1, 2, 3]:
    df = pd.read_csv(f'prices_round_4_day_{day}.csv', delimiter=';')
    price_dfs.append(df)
    print(f"  Day {day}: {len(df):,} rows")

price_data = pd.concat(price_dfs, ignore_index=True)
timestamps = sorted(price_data['timestamp'].unique())
print(f"Total timestamps: {len(timestamps):,}")

# ============================================
# SIMPLE STRATEGY (No external data needed)
# ============================================

class SimpleStrategy:
    def __init__(self):
        self.positions = defaultdict(int)
        self.price_history = defaultdict(list)
        
    def get_features(self, row) -> Dict:
        """Extract features from order book"""
        bid = row.get('bid_price_1', 0)
        ask = row.get('ask_price_1', 0)
        bid_vol = row.get('bid_volume_1', 0)
        ask_vol = row.get('ask_volume_1', 0)
        
        if bid == 0 or ask == 0:
            return None
        
        mid = (bid + ask) / 2
        spread = ask - bid
        total_vol = bid_vol + ask_vol
        imbalance = (bid_vol - ask_vol) / total_vol if total_vol > 0 else 0
        
        return {
            'bid': bid, 'ask': ask, 'mid': mid, 'spread': spread,
            'bid_vol': bid_vol, 'ask_vol': ask_vol, 'imbalance': imbalance
        }
    
    def get_trades(self, product: str, row, current_pos: int, limit: int) -> List[Tuple]:
        """Generate trades based on order book"""
        trades = []
        f = self.get_features(row)
        if not f:
            return trades
        
        # Update price history
        self.price_history[product].append(f['mid'])
        if len(self.price_history[product]) > 20:
            self.price_history[product].pop(0)
        
        # Simple mean reversion
        if len(self.price_history[product]) >= 10:
            sma = sum(self.price_history[product][-10:]) / 10
            momentum = f['mid'] - sma
            
            # Buy when price is below SMA and selling pressure is low
            if momentum < -f['spread'] and current_pos < limit and f['imbalance'] > -0.3:
                size = min(10, limit - current_pos, f['ask_vol'])
                if size > 0:
                    trades.append((product, 'BUY', f['ask'], size))
            
            # Sell when price is above SMA and buying pressure is low
            elif momentum > f['spread'] and current_pos > -limit and f['imbalance'] < 0.3:
                size = min(10, limit + current_pos, f['bid_vol'])
                if size > 0:
                    trades.append((product, 'SELL', f['bid'], size))
        
        # Imbalance trading
        elif abs(f['imbalance']) > 0.5:
            if f['imbalance'] > 0.5 and current_pos < limit:  # Strong buy pressure
                size = min(5, limit - current_pos, f['ask_vol'])
                if size > 0:
                    trades.append((product, 'BUY', f['ask'], size))
            elif f['imbalance'] < -0.5 and current_pos > -limit:  # Strong sell pressure
                size = min(5, limit + current_pos, f['bid_vol'])
                if size > 0:
                    trades.append((product, 'SELL', f['bid'], size))
        
        return trades


# ============================================
# BACKTEST ENGINE
# ============================================

class Backtest:
    def __init__(self, price_df: pd.DataFrame):
        self.price_df = price_df
        self.strategy = SimpleStrategy()
        self.cash = 1_000_000
        self.positions = defaultdict(int)
        self.trades = []
        
        # Position limits
        self.limits = {
            'HYDROGEL_PACK': 200,
            'VELVETFRUIT_EXTRACT': 200,
        }
        for strike in [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]:
            self.limits[f'VEV_{strike}'] = 300
    
    def execute_trade(self, product: str, side: str, price: float, volume: int, timestamp: int):
        """Execute a trade"""
        if volume == 0:
            return False
        
        value = price * volume
        
        if side == 'BUY':
            if self.cash >= value:
                self.cash -= value
                self.positions[product] += volume
                self.trades.append({
                    'timestamp': timestamp, 'product': product, 'side': 'BUY',
                    'price': price, 'volume': volume
                })
                return True
        else:  # SELL
            if self.positions[product] >= volume:
                self.cash += value
                self.positions[product] -= volume
                self.trades.append({
                    'timestamp': timestamp, 'product': product, 'side': 'SELL',
                    'price': price, 'volume': volume
                })
                return True
        return False
    
    def run(self):
        """Run backtest through all timestamps"""
        
        print("\n" + "=" * 70)
        print("RUNNING BACKTEST")
        print("=" * 70)
        
        timestamps = sorted(self.price_df['timestamp'].unique())
        total = len(timestamps)
        
        for i, ts in enumerate(timestamps):
            if i % 10000 == 0 and i > 0:
                print(f"  Progress: {i}/{total} timestamps, Cash: ${self.cash:,.0f}, Trades: {len(self.trades)}")
            
            # Get all products at this timestamp
            ts_data = self.price_df[self.price_df['timestamp'] == ts]
            
            for _, row in ts_data.iterrows():
                product = row['product']
                current_pos = self.positions.get(product, 0)
                limit = self.limits.get(product, 200)
                
                trades = self.strategy.get_trades(product, row, current_pos, limit)
                
                for prod, side, price, vol in trades:
                    self.execute_trade(prod, side, price, vol, ts)
        
        # Calculate final P&L
        print("\n" + "=" * 70)
        print("FINAL P&L CALCULATION")
        print("=" * 70)
        
        # Get final prices
        final_ts = timestamps[-1]
        final_prices = {}
        final_ts_data = self.price_df[self.price_df['timestamp'] == final_ts]
        
        for _, row in final_ts_data.iterrows():
            product = row['product']
            bid = row.get('bid_price_1', 0)
            ask = row.get('ask_price_1', 0)
            if bid > 0 and ask > 0:
                final_prices[product] = (bid + ask) / 2
        
        # Value remaining positions
        position_value = 0
        for product, pos in self.positions.items():
            if pos != 0 and product in final_prices:
                value = pos * final_prices[product]
                position_value += value
                print(f"  {product}: {pos} @ ${final_prices[product]:.2f} = ${value:,.0f}")
        
        total_value = self.cash + position_value
        total_pnl = total_value - 1_000_000
        
        print("\n" + "=" * 70)
        print("FINAL SUMMARY")
        print("=" * 70)
        print(f"""
Initial Capital:     $1,000,000.00
Final Cash:          ${self.cash:,.2f}
Position Value:      ${position_value:,.2f}
─────────────────────────────────
Total Portfolio:     ${total_value:,.2f}
Total P&L:           ${total_pnl:,.0f}
Total Return:        {total_pnl / 1_000_000 * 100:.2f}%

Total Trades:        {len(self.trades)}
""")
        
        if self.trades:
            trade_df = pd.DataFrame(self.trades)
            trade_df.to_csv('round4_backtest_results.csv', index=False)
            print("Trade log exported to: round4_backtest_results.csv")
        
        return total_pnl


# ============================================
# RUN
# ============================================

if __name__ == "__main__":
    backtest = Backtest(price_data)
    pnl = backtest.run()
    print("\nBacktest complete!")