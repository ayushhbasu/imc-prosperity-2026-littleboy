"""
Round 4 Backtest - Simplified Strategy (No observations needed)
Based on: IV surface + flow alpha + mean reversion
"""

import pandas as pd
import numpy as np
import math
import json
from collections import defaultdict
from typing import Dict, List, Tuple

# ============================================
# LOAD DATA
# ============================================

print("=" * 70)
print("ROUND 4 BACKTEST - SIMPLIFIED STRATEGY")
print("=" * 70)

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
# ORDER DEPTH CLASS (Mock)
# ============================================

class OrderDepth:
    def __init__(self):
        self.buy_orders = {}
        self.sell_orders = {}


class Order:
    def __init__(self, product: str, price: float, quantity: int):
        self.product = product
        self.price = price
        self.quantity = quantity


class TradingState:
    def __init__(self, timestamp: int, order_depths: Dict, position: Dict, market_trades: Dict = None):
        self.timestamp = timestamp
        self.order_depths = order_depths
        self.position = position
        self.market_trades = market_trades or {}
        self.traderData = ""
        self.listings = {}
        self.own_trades = {}


class Trade:
    def __init__(self, symbol: str, price: float, quantity: int, buyer: str, seller: str, timestamp: int):
        self.symbol = symbol
        self.price = price
        self.quantity = quantity
        self.buyer = buyer
        self.seller = seller
        self.timestamp = timestamp


# ============================================
# TRADER CLASS (Your simplified version)
# ============================================

class SimpleTrader:
    def __init__(self):
        self.STRIKES = [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]
        self.POSITION_LIMITS = {f"VEV_{k}": 300 for k in self.STRIKES}
        self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"] = 200
        self.POSITION_LIMITS["HYDROGEL_PACK"] = 200
        
    def bs_price(self, S, K, T, sigma):
        if T <= 0 or sigma <= 0:
            return max(0, S - K)
        try:
            d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
            d2 = d1 - sigma * math.sqrt(T)
            N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
            return S * N(d1) - K * N(d2)
        except:
            return max(0, S - K)

    def bs_vega(self, S, K, T, sigma):
        if T <= 0 or sigma <= 0:
            return 0.0
        try:
            d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
            return S * math.sqrt(T) * (1 / math.sqrt(2 * math.pi)) * math.exp(-d1**2 / 2)
        except:
            return 0.0

    def iv(self, price, S, K, T):
        if price <= 0 or S <= 0:
            return 0.3
        sigma = 0.3
        try:
            for _ in range(15):
                price_est = self.bs_price(S, K, T, sigma)
                vega = self.bs_vega(S, K, T, sigma)
                if vega < 1e-6:
                    break
                sigma -= (price_est - price) / vega
                sigma = max(0.05, min(1.5, sigma))
        except:
            pass
        return sigma

    def features(self, od: OrderDepth):
        if not od.buy_orders or not od.sell_orders:
            return 0, 0, 0, 0, 0, 0, 0, 0
        bid = max(od.buy_orders.keys())
        ask = min(od.sell_orders.keys())
        bid_vol = od.buy_orders[bid]
        ask_vol = abs(od.sell_orders[ask])
        mid = (bid + ask) / 2
        spread = ask - bid
        total = bid_vol + ask_vol
        imbalance = (bid_vol - ask_vol) / total if total > 0 else 0
        micro = (bid * ask_vol + ask * bid_vol) / (total + 1e-6)
        return bid, ask, mid, spread, imbalance, micro, bid_vol, ask_vol

    def ema(self, arr, alpha=0.2):
        if not arr:
            return None
        e = arr[0]
        for x in arr[1:]:
            e = alpha * x + (1 - alpha) * e
        return e

    def fit_smile(self, strikes, ivs, S):
        if len(strikes) < 3:
            return None
        m = np.array([k / S for k in strikes])
        return np.polyfit(m, ivs, 2)

    def smile_iv(self, coeffs, K, S):
        m = K / S
        return np.clip(coeffs[0] * m * m + coeffs[1] * m + coeffs[2], 0.05, 0.8)

    def update_traders(self, state, data, mid_prices):
        for product, trades in state.market_trades.items():
            for t in trades:
                trader = t.buyer or t.seller
                if trader is None:
                    continue
                stats = data["traders"].setdefault(trader, {
                    "flow": 0, "aggr": 0, "passive": 0, "impact": 0, "streak": 0
                })
                mid = mid_prices.get(product, t.price)
                signed = t.quantity if t.buyer == trader else -t.quantity
                stats["flow"] += signed
                is_aggr = abs(t.price - mid) > 0.5
                if is_aggr:
                    stats["aggr"] += signed
                else:
                    stats["passive"] += signed
                stats["impact"] = 0.9 * stats["impact"] + 0.1 * abs(t.price - mid)
                if signed > 0:
                    stats["streak"] = max(1, stats["streak"] + 1)
                else:
                    stats["streak"] = min(-1, stats["streak"] - 1)

    def flow_alpha(self, data):
        alpha = 0
        for t in data["traders"].values():
            weight = abs(t["aggr"]) + t["impact"]
            if abs(t["streak"]) > 5:
                alpha += weight * np.sign(t["flow"])
            else:
                alpha -= 0.3 * weight * np.sign(t["flow"])
        return alpha

    def execute(self, product, bid, ask, mid, spread, fair, signal, pos, limit):
        orders = []
        inventory_skew = -0.002 * pos
        fair_adj = fair + signal + inventory_skew
        buy_edge = fair_adj - ask
        sell_edge = bid - fair_adj
        size = int(10 + 30 * np.tanh(abs(signal)))
        size = max(1, min(size, 30))

        if buy_edge > 1:
            qty = min(size, limit - pos)
            if qty > 0:
                orders.append(Order(product, ask, qty))
        elif sell_edge > 1:
            qty = min(size, limit + pos)
            if qty > 0:
                orders.append(Order(product, bid, -qty))
        else:
            buy_px = int(fair_adj - spread / 2)
            sell_px = int(fair_adj + spread / 2)
            if pos < limit:
                orders.append(Order(product, buy_px, size))
            if pos > -limit:
                orders.append(Order(product, sell_px, -size))
        return orders

    def run(self, state: TradingState):
        data = json.loads(state.traderData) if state.traderData else {
            "hist": {}, "iv_hist": {}, "traders": {}
        }
        result = {}
        mid_prices = {}

        od_u = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not od_u or not od_u.buy_orders or not od_u.sell_orders:
            return result, 0, json.dumps(data)

        bid_u, ask_u, S, spread_u, imb, micro, _, _ = self.features(od_u)
        mid_prices["VELVETFRUIT_EXTRACT"] = S
        T = 4 / 252

        hist = data["hist"].setdefault("UNDER", [])
        hist.append(S)
        if len(hist) > 50:
            hist.pop(0)

        ema_u = self.ema(hist)
        mr_alpha = -(S - ema_u) if ema_u else 0

        strikes, ivs = [], []
        for k in self.STRIKES:
            p = f"VEV_{k}"
            od = state.order_depths.get(p)
            if not od or not od.buy_orders or not od.sell_orders:
                continue
            bid, ask, mid, *_ = self.features(od)
            iv_val = self.iv(mid, S, k, T)
            strikes.append(k)
            ivs.append(iv_val)
            mid_prices[p] = mid

        coeffs = self.fit_smile(strikes, ivs, S)
        self.update_traders(state, data, mid_prices)
        flow_alpha = self.flow_alpha(data)

        for k in self.STRIKES:
            product = f"VEV_{k}"
            od = state.order_depths.get(product)
            if not od or not od.buy_orders or not od.sell_orders:
                continue
            bid, ask, mid, spread, *_ = self.features(od)
            pos = state.position.get(product, 0)
            limit = self.POSITION_LIMITS[product]

            if coeffs is not None:
                fair_iv = self.smile_iv(coeffs, k, S)
            else:
                fair_iv = 0.3

            fair_price = self.bs_price(S, k, T, fair_iv)
            market_iv = self.iv(mid, S, k, T)
            iv_dev = market_iv - fair_iv

            hist_iv = data["iv_hist"].setdefault(product, [])
            hist_iv.append(iv_dev)
            if len(hist_iv) > 20:
                hist_iv.pop(0)

            iv_alpha = -(iv_dev - np.mean(hist_iv)) if len(hist_iv) > 5 else 0
            signal = 8 * iv_alpha + 10 * flow_alpha + 0.05 * mr_alpha

            orders = self.execute(product, bid, ask, mid, spread, fair_price, signal, pos, limit)
            if orders:
                result[product] = orders

        # Underlying trade
        pos_u = state.position.get("VELVETFRUIT_EXTRACT", 0)
        if abs(mr_alpha) > 2:
            size = int(20 + 20 * np.tanh(abs(mr_alpha)))
            size = min(size, 30, self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"] - abs(pos_u))
            if size > 0:
                if mr_alpha > 0:
                    result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", ask_u, size)]
                else:
                    result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", bid_u, -size)]

        return result, 0, json.dumps(data)


# ============================================
# BACKTEST ENGINE
# ============================================

class Backtest:
    def __init__(self, price_df: pd.DataFrame):
        self.price_df = price_df
        self.trader = SimpleTrader()
        self.cash = 1_000_000
        self.positions = defaultdict(int)
        self.trades = []
        
    def build_order_depth(self, row) -> OrderDepth:
        od = OrderDepth()
        for i in range(1, 4):
            bid_price = row.get(f'bid_price_{i}', 0)
            bid_vol = row.get(f'bid_volume_{i}', 0)
            if pd.notna(bid_price) and pd.notna(bid_vol) and bid_price > 0 and bid_vol > 0:
                od.buy_orders[bid_price] = bid_vol
            
            ask_price = row.get(f'ask_price_{i}', 0)
            ask_vol = row.get(f'ask_volume_{i}', 0)
            if pd.notna(ask_price) and pd.notna(ask_vol) and ask_price > 0 and ask_vol > 0:
                od.sell_orders[ask_price] = -ask_vol
        return od
    
    def build_market_trades(self, ts: int, trades_df: pd.DataFrame) -> Dict:
        ts_trades = trades_df[trades_df['timestamp'] == ts] if trades_df is not None else pd.DataFrame()
        market_trades = defaultdict(list)
        for _, row in ts_trades.iterrows():
            trade = Trade(
                symbol=row['symbol'],
                price=row['price'],
                quantity=row['quantity'],
                buyer=row.get('buyer', ''),
                seller=row.get('seller', ''),
                timestamp=ts
            )
            market_trades[row['symbol']].append(trade)
        return dict(market_trades)
    
    def execute_order(self, product: str, price: float, quantity: int, timestamp: int):
        if quantity == 0:
            return False
        value = price * abs(quantity)
        if quantity > 0:  # Buy
            if self.cash >= value:
                self.cash -= value
                self.positions[product] += quantity
                self.trades.append({
                    'timestamp': timestamp, 'product': product, 'side': 'BUY',
                    'price': price, 'quantity': quantity
                })
                return True
        else:  # Sell
            if self.positions[product] >= -quantity:
                self.cash += value
                self.positions[product] += quantity
                self.trades.append({
                    'timestamp': timestamp, 'product': product, 'side': 'SELL',
                    'price': price, 'quantity': -quantity
                })
                return True
        return False
    
    def run(self):
        print("\n" + "=" * 70)
        print("RUNNING BACKTEST")
        print("=" * 70)
        
        timestamps = sorted(self.price_df['timestamp'].unique())
        total = len(timestamps)
        
        for i, ts in enumerate(timestamps):
            if i % 5000 == 0 and i > 0:
                print(f"  Progress: {i}/{total} timestamps, Cash: ${self.cash:,.0f}, Trades: {len(self.trades)}")
            
            ts_data = self.price_df[self.price_df['timestamp'] == ts]
            if len(ts_data) == 0:
                continue
            
            order_depths = {}
            for _, row in ts_data.iterrows():
                product = row['product']
                order_depths[product] = self.build_order_depth(row)
            
            state = TradingState(ts, order_depths, dict(self.positions), {})
            
            try:
                orders_dict, conversions, trader_data = self.trader.run(state)
                for product, orders in orders_dict.items():
                    for order in orders:
                        self.execute_order(product, order.price, order.quantity, ts)
            except Exception as e:
                if i < 100:
                    print(f"  Error at ts={ts}: {e}")
                continue
        
        # Calculate final P&L
        print("\n" + "=" * 70)
        print("FINAL P&L CALCULATION")
        print("=" * 70)
        
        final_ts = timestamps[-1]
        final_prices = {}
        final_ts_data = self.price_df[self.price_df['timestamp'] == final_ts]
        for _, row in final_ts_data.iterrows():
            product = row['product']
            bid = row.get('bid_price_1', 0)
            ask = row.get('ask_price_1', 0)
            if bid > 0 and ask > 0:
                final_prices[product] = (bid + ask) / 2
        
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