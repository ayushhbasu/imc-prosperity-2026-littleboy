"""
Round 3 Trading Strategy - VEV Arbitrage & Market Making
"""

import pandas as pd
import numpy as np
from scipy.stats import norm
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict

# ============================================
# CONFIGURATION
# ============================================

@dataclass
class Trade:
    timestamp: int
    product: str
    side: str
    price: float
    volume: int
    reason: str
    pnl_impact: float = 0.0

@dataclass 
class Position:
    product: str
    volume: int = 0
    avg_price: float = 0.0
    
    def update(self, side: str, price: float, volume: int):
        if side == 'BUY':
            total_cost = self.avg_price * self.volume + price * volume
            self.volume += volume
            self.avg_price = total_cost / self.volume if self.volume > 0 else 0
        else:
            if self.volume >= volume:
                self.volume -= volume
                if self.volume == 0:
                    self.avg_price = 0.0


class VEVArbitrageStrategy:
    def __init__(self, initial_capital: float = 1000000):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.positions: Dict[str, Position] = defaultdict(lambda: Position(""))
        self.trades: List[Trade] = []
        self.days_to_expiry = 7
        self.risk_free_rate = 0.02
        
    def get_product_data(self, data: pd.DataFrame, product: str, timestamp: int) -> Optional[pd.Series]:
        rows = data[(data['timestamp'] == timestamp) & (data['product'] == product)]
        if rows.empty:
            return None
        return rows.iloc[0]
    
    def get_velvetfruit_price(self, data: pd.DataFrame, timestamp: int) -> float:
        row = self.get_product_data(data, 'VELVETFRUIT_EXTRACT', timestamp)
        return row['mid_price'] if row is not None else 0.0
    
    def get_hydrogel_price(self, data: pd.DataFrame, timestamp: int) -> float:
        row = self.get_product_data(data, 'HYDROGEL_PACK', timestamp)
        return row['mid_price'] if row is not None else 0.0
    
    def calculate_intrinsic_value(self, strike: int, underlying: float) -> float:
        return max(0, underlying - strike)
    
    def check_free_options(self, price_data: pd.DataFrame, timestamp: int) -> List[Tuple[str, str, float, int]]:
        opportunities = []
        for product in ['VEV_6000', 'VEV_6500']:
            # Skip if we already have too many (max 500)
            if self.positions[product].volume > 500:
                continue
                
            row = self.get_product_data(price_data, product, timestamp)
            if row is not None:
                ask_price = row['ask_price_1']
                ask_volume = row['ask_volume_1']
                if ask_price <= 1 and ask_volume > 0:
                    # Max 10 per trade, max 500 total
                    volume = min(ask_volume, 10, 500 - self.positions[product].volume)
                    if volume > 0:
                        opportunities.append(('BUY', product, ask_price, volume))
        return opportunities
    
    def execute_trade(self, side: str, product: str, price: float, volume: int, 
                     reason: str, timestamp: int) -> bool:
        trade_value = price * volume
        
        if side == 'BUY':
            if trade_value > self.capital:
                return False
            self.capital -= trade_value
            self.positions[product].update('BUY', price, volume)
            trade = Trade(timestamp, product, side, price, volume, reason, 0)
            self.trades.append(trade)
            print(f"  [EXECUTED] {side} {volume} {product} @ {price:.2f} - {reason}")
            return True
        else:
            if self.positions[product].volume < volume:
                return False
            pnl = (price - self.positions[product].avg_price) * volume
            self.capital += trade_value
            self.positions[product].update('SELL', price, volume)
            trade = Trade(timestamp, product, side, price, volume, reason, pnl)
            self.trades.append(trade)
            print(f"  [EXECUTED] {side} {volume} {product} @ {price:.2f} - {reason}")
            return True
    
    def run_strategy(self, price_data: pd.DataFrame, trade_data: pd.DataFrame):
        print("=" * 80)
        print("VEV ARBITRAGE STRATEGY - ROUND 3")
        print("=" * 80)
        print(f"Initial Capital: ${self.initial_capital:,.2f}")
        
        timestamps = sorted(price_data['timestamp'].unique())
        print(f"Processing {len(timestamps)} timestamps...")
        print()
        
        trade_count = 0
        
        for i, ts in enumerate(timestamps):
            # Print progress every 1000 timestamps
            if i % 1000 == 0:
                print(f"  Progress: {i}/{len(timestamps)} timestamps, {len(self.trades)} trades executed", end='\r')
            
            # Check for free options
            free_opts = self.check_free_options(price_data, ts)
            for side, product, price, volume in free_opts:
                if self.execute_trade(side, product, price, volume, "Free/cheap option", ts):
                    trade_count += 1
        
        print()  # New line after progress bar
        
        # Calculate final values
        print()
        print("=" * 80)
        print("PERFORMANCE SUMMARY")
        print("=" * 80)
        print(f"Total Trades Executed: {len(self.trades)}")
        print(f"Remaining Cash: ${self.capital:,.2f}")
        
        # Calculate total position value
        total_position_value = 0
        for product, pos in self.positions.items():
            if pos.volume > 0:
                total_position_value += pos.avg_price * pos.volume
                print(f"  {product}: {pos.volume} units @ {pos.avg_price:.2f} = ${pos.avg_price * pos.volume:,.2f}")
        
        print(f"\nTotal Position Value: ${total_position_value:,.2f}")
        print(f"Total Portfolio Value: ${self.capital + total_position_value:,.2f}")
        print(f"Total Return: ${(self.capital + total_position_value) - self.initial_capital:,.2f}")
        
        return self.trades, self.capital, self.positions


# ============================================
# LOAD DATA FUNCTION
# ============================================

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and merge price and trade CSV files for days 0, 1, 2"""
    
    price_files = [
        'prices_round_3_day_0.csv',
        'prices_round_3_day_1.csv', 
        'prices_round_3_day_2.csv'
    ]
    
    price_dfs = []
    for f in price_files:
        print(f"Loading {f}...")
        df = pd.read_csv(f, delimiter=';')
        print(f"  Loaded {len(df)} rows")
        price_dfs.append(df)
    
    price_data = pd.concat(price_dfs, ignore_index=True)
    print(f"Total price rows: {len(price_data)}")
    
    trade_files = [
        'trades_round_3_day_0.csv',
        'trades_round_3_day_1.csv',
        'trades_round_3_day_2.csv'
    ]
    
    trade_dfs = []
    for f in trade_files:
        print(f"Loading {f}...")
        df = pd.read_csv(f, delimiter=';')
        print(f"  Loaded {len(df)} rows")
        trade_dfs.append(df)
    
    trade_data = pd.concat(trade_dfs, ignore_index=True)
    print(f"Total trade rows: {len(trade_data)}")
    
    return price_data, trade_data


def export_trade_log(trades: List[Trade], filename: str = "trade_log.csv"):
    if not trades:
        print("No trades to export")
        return
    
    trade_df = pd.DataFrame([{
        'timestamp': t.timestamp,
        'product': t.product,
        'side': t.side,
        'price': t.price,
        'volume': t.volume,
        'reason': t.reason,
        'pnl_impact': t.pnl_impact
    } for t in trades])
    
    trade_df.to_csv(filename, index=False)
    print(f"Trade log exported to {filename}")


# ============================================
# MAIN
# ============================================

def main():
    try:
        price_data, trade_data = load_data()
        
        strategy = VEVArbitrageStrategy(initial_capital=1000000)
        trades, final_capital, positions = strategy.run_strategy(price_data, trade_data)
        
        export_trade_log(trades, "round_3_trade_log.csv")
        
        print("\n" + "=" * 80)
        print("STRATEGY EXECUTION COMPLETE")
        print("=" * 80)
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()