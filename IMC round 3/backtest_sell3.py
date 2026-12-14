"""
Complete Backtest for Advanced Options Strategy
Includes: BlackScholes, Trader class, and backtest loop
"""

import pandas as pd
import numpy as np
import math
from scipy.stats import norm
from collections import defaultdict
from typing import Dict, List, Tuple

# ============================================
# BLACK-SCHOLES MODEL
# ============================================

class BlackScholes:
    """Black-Scholes options pricing model with Greeks"""
    
    @staticmethod
    def d1(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        if T <= 0 or sigma <= 0:
            return float('inf') if S > K else float('-inf')
        return (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    
    @staticmethod
    def d2(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        return BlackScholes.d1(S, K, T, sigma, r) - sigma * math.sqrt(T)
    
    @staticmethod
    def call_price(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        if T <= 0:
            return max(0, S - K)
        d1 = BlackScholes.d1(S, K, T, sigma, r)
        d2 = BlackScholes.d2(S, K, T, sigma, r)
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    
    @staticmethod
    def delta_call(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        if T <= 0:
            return 1.0 if S > K else 0.0
        return norm.cdf(BlackScholes.d1(S, K, T, sigma, r))
    
    @staticmethod
    def gamma(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        if T <= 0:
            return 0.0
        d1 = BlackScholes.d1(S, K, T, sigma, r)
        return norm.pdf(d1) / (S * sigma * math.sqrt(T))
    
    @staticmethod
    def vega(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        if T <= 0:
            return 0.0
        d1 = BlackScholes.d1(S, K, T, sigma, r)
        return S * norm.pdf(d1) * math.sqrt(T) / 100


# ============================================
# POSITION LIMITS
# ============================================

STRIKES = [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]

POSITION_LIMITS = {
    'HYDROGEL_PACK': 200,
    'VELVETFRUIT_EXTRACT': 200,
}

MAX_SIZING = {strike: 300 for strike in STRIKES}
for strike in STRIKES:
    POSITION_LIMITS[f'VEV_{strike}'] = MAX_SIZING[strike]

# Strategy parameters
MAX_DELTA_EXPOSURE = 500
IMPLIED_VOL_THRESHOLD = 0.05  # 5% premium threshold
HISTORICAL_VOL_WINDOW = 8
DAYS_TO_EXPIRY = 5
ANNUALIZATION_FACTOR = 252
HEDGE_THRESHOLD = 35


# ============================================
# TRADER CLASS
# ============================================

class Trader:
    def __init__(self):
        self.positions = defaultdict(int)
        self.price_history = {f'VEV_{strike}': [] for strike in STRIKES}
        self.price_history['VELVETFRUIT_EXTRACT'] = []
        self.price_history['HYDROGEL_PACK'] = []
        self.implied_vols = {}
        self.historical_vol = 0.25
        self.net_delta = 0.0
        self.net_vega = 0.0
        self.total_trades = 0
        self.cash = 1_000_000
        self.filled_positions = defaultdict(int)
    
    def get_vol_with_smile(self, K: float, S: float, T: float) -> float:
        moneyness = K / S
        smile_factor = 1.0 + 0.5 * (moneyness - 1.0) ** 2
        term_factor = 1.0 + 0.1 * (5 - T * 252) / 5
        return self.historical_vol * smile_factor * term_factor
    
    def update_historical_volatility(self) -> None:
        prices = self.price_history['VELVETFRUIT_EXTRACT']
        if len(prices) < HISTORICAL_VOL_WINDOW:
            return
        returns = []
        for i in range(1, len(prices)):
            if prices[i-1] > 0:
                returns.append(math.log(prices[i] / prices[i-1]))
        if len(returns) < 2:
            return
        current_vol = np.std(returns) * math.sqrt(ANNUALIZATION_FACTOR)
        self.historical_vol = 0.7 * self.historical_vol + 0.3 * current_vol
        self.historical_vol = max(0.12, min(0.60, self.historical_vol))
    
    def evaluate_option(self, product: str, S: float, bid: float, T: float) -> Tuple[str, float, int]:
        if product not in self.price_history or bid <= 0:
            return 'NONE', 0, 0
        
        strike = int(product.split('_')[1])
        vol_smile = self.get_vol_with_smile(strike, S, T)
        fair_price = BlackScholes.call_price(S, strike, T, vol_smile)
        
        if fair_price <= 0:
            return 'NONE', 0, 0
        
        premium_pct = (bid - fair_price) / fair_price
        
        if premium_pct >= IMPLIED_VOL_THRESHOLD:
            current_pos = self.positions.get(product, 0)
            max_pos = POSITION_LIMITS.get(product, 0)
            
            if current_pos <= -max_pos:
                return 'NONE', 0, 0
            
            remaining = max_pos + current_pos
            size = min(60, remaining)
            
            if self.filled_positions[product] + size > max_pos:
                size = max_pos - self.filled_positions[product]
            
            if size > 0:
                return 'SELL', premium_pct, size
        
        return 'NONE', 0, 0
    
    def update_greeks(self, S: float, T: float) -> None:
        self.net_delta = 0
        self.net_vega = 0
        for product, pos in self.positions.items():
            if product.startswith('VEV_') and pos != 0:
                strike = int(product.split('_')[1])
                iv = self.implied_vols.get(product, self.historical_vol)
                self.net_delta += pos * BlackScholes.delta_call(S, strike, T, iv)
    
    def delta_hedge(self, S: float, T: float, market_data: Dict) -> int:
        self.update_greeks(S, T)
        
        if abs(self.net_delta) <= MAX_DELTA_EXPOSURE:
            return 0
        
        if self.net_delta > MAX_DELTA_EXPOSURE:
            hedge_needed = self.net_delta - MAX_DELTA_EXPOSURE
        else:
            hedge_needed = self.net_delta + MAX_DELTA_EXPOSURE
        
        hedge_needed = hedge_needed * 0.5
        hedge_needed = max(-HEDGE_THRESHOLD, min(HEDGE_THRESHOLD, hedge_needed))
        
        if abs(hedge_needed) < 10:
            return 0
        
        current_underlying = self.positions.get('VELVETFRUIT_EXTRACT', 0)
        
        if hedge_needed > 0:
            max_buy = POSITION_LIMITS['VELVETFRUIT_EXTRACT'] - current_underlying
            size = min(int(hedge_needed), max_buy, 50)
            return size if size > 0 else 0
        else:
            max_sell = POSITION_LIMITS['VELVETFRUIT_EXTRACT'] + current_underlying
            size = max(-int(abs(hedge_needed)), -max_sell, -50)
            return size if size < 0 else 0
    
    def run(self, market_data: Dict) -> List[Dict]:
        trades = []
        
        underlying = market_data.get('VELVETFRUIT_EXTRACT', {})
        S = (underlying.get('bid', 0) + underlying.get('ask', 0)) / 2
        if S == 0:
            return []
        
        T = DAYS_TO_EXPIRY / ANNUALIZATION_FACTOR
        
        # Update price history
        for product, data in market_data.items():
            if product in self.price_history:
                bid = data.get('bid', 0)
                ask = data.get('ask', 0)
                mid = (bid + ask) / 2 if bid > 0 and ask > 0 else 0
                if mid > 0:
                    self.price_history[product].append(mid)
                    if len(self.price_history[product]) > 100:
                        self.price_history[product] = self.price_history[product][-100:]
        
        # Update volatility
        self.update_historical_volatility()
        
        # Sell overpriced options
        for product in list(self.price_history.keys()):
            if not product.startswith('VEV_'):
                continue
            data = market_data.get(product, {})
            bid = data.get('bid', 0)
            action, confidence, size = self.evaluate_option(product, S, bid, T)
            
            if action == 'SELL' and size > 0:
                trades.append({'product': product, 'side': 'SELL', 'price': bid, 'volume': size})
                self.positions[product] -= size
                self.filled_positions[product] += size
                self.total_trades += 1
        
        # Delta hedging
        hedge_size = self.delta_hedge(S, T, market_data)
        if hedge_size != 0:
            underlying_data = market_data.get('VELVETFRUIT_EXTRACT', {})
            if hedge_size > 0:
                best_ask = underlying_data.get('ask', 0)
                if best_ask > 0:
                    trades.append({'product': 'VELVETFRUIT_EXTRACT', 'side': 'BUY', 
                                  'price': best_ask, 'volume': hedge_size})
                    self.positions['VELVETFRUIT_EXTRACT'] += hedge_size
            else:
                best_bid = underlying_data.get('bid', 0)
                if best_bid > 0:
                    trades.append({'product': 'VELVETFRUIT_EXTRACT', 'side': 'SELL', 
                                  'price': best_bid, 'volume': -hedge_size})
                    self.positions['VELVETFRUIT_EXTRACT'] += hedge_size
        
        return trades


# ============================================
# BACKTEST LOOP
# ============================================

print("=" * 70)
print("BACKTEST: ADVANCED OPTIONS STRATEGY")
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
trader.cash = 1_000_000

# Track trades
all_trades = []

print("\n" + "=" * 70)
print("RUNNING BACKTEST")
print("=" * 70)

for i, ts in enumerate(timestamps):
    if i % 2000 == 0:
        print(f"  Progress: {i}/{len(timestamps)} timestamps, Cash: ${trader.cash:,.0f}", end='\r')
    
    ts_data = df[df['timestamp'] == ts]
    market_data = {}
    
    for _, row in ts_data.iterrows():
        market_data[row['product']] = {
            'bid': row['bid_price_1'],
            'ask': row['ask_price_1'],
            'mid': row['mid_price']
        }
    
    trades = trader.run(market_data)
    
    for trade in trades:
        product = trade['product']
        side = trade['side']
        price = trade['price']
        volume = trade['volume']
        
        if price <= 0 or volume <= 0:
            continue
        
        value = price * volume
        
        if side == 'BUY':
            if trader.cash >= value:
                trader.cash -= value
                all_trades.append({
                    'timestamp': ts, 'product': product, 'side': 'BUY',
                    'price': price, 'volume': volume, 'value': value
                })
        else:
            trader.cash += value
            all_trades.append({
                'timestamp': ts, 'product': product, 'side': 'SELL',
                'price': price, 'volume': volume, 'value': value
            })

print("\n")

# ============================================
# FINAL P&L
# ============================================

print("\n" + "=" * 70)
print("FINAL P&L CALCULATION")
print("=" * 70)

final_ts = timestamps[-1]
final_data = df[df['timestamp'] == final_ts]
final_velvet = final_data[final_data['product'] == 'VELVETFRUIT_EXTRACT'].iloc[0]['mid_price']
print(f"\nFinal Velvetfruit: {final_velvet:.2f}")

position_value = 0
for product, pos in trader.positions.items():
    if pos != 0:
        if product.startswith('VEV_'):
            strike = int(product.split('_')[1])
            intrinsic = max(0, final_velvet - strike)
            position_value += pos * intrinsic
            print(f"  {product}: {pos} units × ${intrinsic:.2f} = ${pos * intrinsic:,.0f}")
        elif product == 'VELVETFRUIT_EXTRACT':
            position_value += pos * final_velvet
            print(f"  VELVETFRUIT: {pos} units × ${final_velvet:.2f} = ${pos * final_velvet:,.0f}")

final_portfolio = trader.cash + position_value
total_pnl = final_portfolio - 1_000_000

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"""
Initial Capital:     $1,000,000.00
Final Cash:          ${trader.cash:,.2f}
Position Value:      ${position_value:,.2f}
─────────────────────────────────
Total Portfolio:     ${final_portfolio:,.2f}
Total P&L:           ${total_pnl:,.0f}
Total Return:        {total_pnl / 1_000_000 * 100:.2f}%

Total Trades:        {len(all_trades)}
""")

if all_trades:
    trade_df = pd.DataFrame(all_trades)
    trade_df.to_csv('advanced_strategy_trades.csv', index=False)
    print(f"Trade log exported to: advanced_strategy_trades.csv")

print("=" * 70)