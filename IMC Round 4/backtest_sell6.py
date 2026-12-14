"""
Round 4 Backtest - Complete Self-Contained Script
Includes both the strategy and backtest engine
"""

import pandas as pd
import numpy as np
import math
import json
from collections import defaultdict
from typing import Dict, List

# ============================================
# MOCK CLASSES FOR BACKTEST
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

class Trade:
    def __init__(self, symbol: str, price: float, quantity: int, buyer: str, seller: str, timestamp: int):
        self.symbol = symbol
        self.price = price
        self.quantity = quantity
        self.buyer = buyer
        self.seller = seller
        self.timestamp = timestamp

class TradingState:
    def __init__(self, timestamp: int, listings: dict, order_depths: dict,
                 own_trades: dict, market_trades: dict, position: dict, observations=None):
        self.timestamp = timestamp
        self.listings = listings
        self.order_depths = order_depths
        self.own_trades = own_trades
        self.market_trades = market_trades
        self.position = position
        self.observations = observations
        self.traderData = ""


# ============================================
# YOUR TRADER CLASS (PASTE HERE)
# ============================================
class Trader:

    STRIKES = [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]

    POSITION_LIMITS = {f"VEV_{k}": 300 for k in STRIKES}
    POSITION_LIMITS["VELVETFRUIT_EXTRACT"] = 200
    POSITION_LIMITS["HYDROGEL_PACK"] = 200

    CONVERSION_LIMIT = 10

    # =========================
    # BLACK SCHOLES
    # =========================
    def bs_price(self, S, K, T, sigma):
        if T <= 0:
            return max(0, S - K)
        d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
        return S * N(d1) - K * N(d2)

    def bs_delta(self, S, K, T, sigma):
        if T <= 0:
            return 1 if S > K else 0
        d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
        return 0.5 * (1 + math.erf(d1 / math.sqrt(2)))

    def iv(self, price, S, K, T):
        sigma = 0.3
        for _ in range(10):
            try:
                d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
                price_est = self.bs_price(S, K, T, sigma)
                vega = S * math.sqrt(T) * (1 / math.sqrt(2 * math.pi)) * math.exp(-d1**2 / 2)
                if vega < 1e-6:
                    break
                sigma -= (price_est - price) / vega
                sigma = max(0.05, min(1.0, sigma))
            except:
                break
        return sigma

    # =========================
    # FEATURES
    # =========================
    def features(self, od: OrderDepth):
        if not od.buy_orders or not od.sell_orders:
            return None

        bid = max(od.buy_orders.keys())
        ask = min(od.sell_orders.keys())

        bid_vol = od.buy_orders[bid]
        ask_vol = abs(od.sell_orders[ask])

        mid = (bid + ask) / 2
        spread = ask - bid

        imbalance = (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-6)
        micro = (bid * ask_vol + ask * bid_vol) / (bid_vol + ask_vol + 1e-6)

        return {
            "bid": bid, "ask": ask, "mid": mid, "spread": spread,
            "imbalance": imbalance, "micro": micro,
            "bid_vol": bid_vol, "ask_vol": ask_vol
        }

    # =========================
    # EXECUTION ENGINE
    # =========================
    def execute(self, product, m, fair, signal, pos, limit, flow_signal):
        orders = []

        signal = np.tanh(signal) * 2

        inv_skew = -0.05 * (pos / limit) if limit > 0 else 0
        micro_alpha = 0.1 * (m["micro"] - m["mid"]) * (1 - abs(m["imbalance"]))

        fair_adj = fair + signal + inv_skew + micro_alpha

        buy_edge = fair_adj - m["ask"]
        sell_edge = m["bid"] - fair_adj

        spread = m["spread"]

        base_size = int(5 + 10 * abs(signal))
        base_size = min(base_size, 20)

        aggression = min(1.5, abs(signal) / (spread + 1e-6))

        if signal * flow_signal > 0:
            aggression *= 1.2

        remaining = limit - pos if signal > 0 else limit + pos
        remaining = max(0, remaining)
        used = 0

        if buy_edge > 1.0 and pos < limit:
            size = int(base_size * aggression * 0.5)
            size = min(size, m["ask_vol"], remaining - used)
            if size > 0:
                orders.append(Order(product, m["ask"], size))
                used += size

        if sell_edge > 1.0 and pos > -limit:
            size = int(base_size * aggression * 0.5)
            size = min(size, m["bid_vol"], remaining - used)
            if size > 0:
                orders.append(Order(product, m["bid"], -size))
                used += size

        if abs(m["imbalance"]) < 0.8:
            buy_px = m["bid"] + 1 if m["imbalance"] > 0 else m["bid"]
            sell_px = m["ask"] - 1 if m["imbalance"] < 0 else m["ask"]

            if buy_px < m["ask"] and pos < limit:
                size = min(int(m["bid_vol"] * 0.5), remaining - used, 10)
                if size > 0:
                    orders.append(Order(product, buy_px, size))
                    used += size

            if sell_px > m["bid"] and pos > -limit:
                size = min(int(m["ask_vol"] * 0.5), remaining - used, 10)
                if size > 0:
                    orders.append(Order(product, sell_px, -size))
                    used += size

        return orders

    # =========================
    # SMILE
    # =========================
    def smile_iv(self, K, S, strikes, ivs):
        if len(strikes) < 4 or np.std(ivs) < 0.01:
            return 0.3
        m = np.array([k / S for k in strikes])
        coeffs = np.polyfit(m, ivs, 2)
        val = coeffs[0] * (K / S) ** 2 + coeffs[1] * (K / S) + coeffs[2]
        atm_iv = ivs[len(ivs) // 2]
        return np.clip(val, atm_iv - 0.1, atm_iv + 0.1)

    # =========================
    # FLOW
    # =========================
    def update_traders(self, state, data):
        for trades in state.market_trades.values():
            for t in trades:
                trader = t.buyer or t.seller
                if trader is None:
                    continue
                stats = data["traders"].setdefault(trader, {"flow": 0.0})
                signed = t.quantity if t.buyer == trader else -t.quantity
                stats["flow"] = 0.9 * stats["flow"] + 0.1 * signed

    def flow_alpha(self, data):
        flows = [t["flow"] for t in data["traders"].values()]
        if not flows:
            return 0
        alpha = sum(np.sign(f) * min(abs(f), 20) for f in flows)
        return np.tanh(alpha / 40)

    # =========================
    # HYDROGEL
    # =========================
    def hydrogel(self, state):
        product = "HYDROGEL_PACK"
        od = state.order_depths.get(product)
        obs = None
        if state.observations:
            obs = state.observations.conversionObservations.get(product)

        if not od or not obs or not od.buy_orders or not od.sell_orders:
            return [], 0

        best_bid = max(od.buy_orders.keys())
        best_ask = min(od.sell_orders.keys())

        ex_bid = obs.bidPrice - obs.exportTariff - obs.transportFees
        ex_ask = obs.askPrice + obs.importTariff + obs.transportFees

        pos = state.position.get(product, 0)
        limit = self.POSITION_LIMITS[product]

        orders = []
        conversions = 0

        if best_bid > ex_ask + 1 and pos > -limit:
            size = min(self.CONVERSION_LIMIT, limit + pos)
            if size > 0:
                orders.append(Order(product, best_bid, -size))
                conversions = size

        elif best_ask < ex_bid - 1 and pos < limit:
            size = min(self.CONVERSION_LIMIT, limit - pos)
            if size > 0:
                orders.append(Order(product, best_ask, size))
                conversions = -size

        if conversions == 0 and abs(pos) > 20:
            recycle = min(self.CONVERSION_LIMIT, abs(pos))
            conversions = -recycle if pos > 0 else recycle

        return orders, conversions

    # =========================
    # MAIN
    # =========================
    def run(self, state: TradingState):
        try:
            data = json.loads(state.traderData) if state.traderData else {
                "hist": [], "traders": {}
            }
        except:
            data = {"hist": [], "traders": {}}

        result = {}

        # HYDROGEL
        h_orders, conv = self.hydrogel(state)
        if h_orders:
            result["HYDROGEL_PACK"] = h_orders

        # UNDERLYING
        od_u = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not od_u:
            return result, conv, json.dumps(data)

        m_u = self.features(od_u)
        if not m_u:
            return result, conv, json.dumps(data)

        S = m_u["mid"]
        T = 4 / 252

        # history
        data["hist"].append(S)
        if len(data["hist"]) > 50:
            data["hist"].pop(0)

        returns = np.diff(data["hist"]) if len(data["hist"]) > 1 else [0]
        vol = np.std(returns) if len(returns) > 5 else 1
        trend = data["hist"][-1] - data["hist"][0] if len(data["hist"]) > 10 else 0

        mr_signal = -(S - np.mean(data["hist"])) / (vol + 1e-6)
        if abs(trend) > 2 * vol:
            mr_signal *= 0.3

        # surface
        strikes, ivs = [], []
        for k in self.STRIKES:
            od = state.order_depths.get(f"VEV_{k}")
            if not od:
                continue
            m = self.features(od)
            if not m:
                continue
            strikes.append(k)
            ivs.append(self.iv(m["mid"], S, k, T))

        # flow
        self.update_traders(state, data)
        flow_signal = self.flow_alpha(data)

        total_pos = sum(abs(state.position.get(f"VEV_{k}", 0)) for k in self.STRIKES)
        risk_scale = max(0.3, 1 - total_pos / 3000)

        net_delta = 0

        for k in self.STRIKES:
            product = f"VEV_{k}"
            od = state.order_depths.get(product)
            if not od:
                continue

            m = self.features(od)
            if not m:
                continue

            pos = state.position.get(product, 0)
            limit = self.POSITION_LIMITS[product]

            market_iv = self.iv(m["mid"], S, k, T)
            fair_iv = self.smile_iv(k, S, strikes, ivs)

            fair_price = self.bs_price(S, k, T, fair_iv)

            iv_diff = market_iv - fair_iv
            iv_signal = -np.tanh(iv_diff * 3) * 2

            signal = (0.6 * iv_signal + 0.2 * mr_signal + 0.3 * flow_signal) * risk_scale

            orders = self.execute(product, m, fair_price, signal, pos, limit, flow_signal)

            if orders:
                result[product] = orders

            delta = self.bs_delta(S, k, T, fair_iv)
            net_delta += pos * delta

        # hedge
        pos_u = state.position.get("VELVETFRUIT_EXTRACT", 0)
        hedge_needed = int(-net_delta - pos_u)

        if abs(hedge_needed) > 8:
            size = min(abs(hedge_needed), 20)
            if hedge_needed > 0:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["ask"], size)]
            else:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["bid"], -size)]

        return result, conv, json.dumps(data)


# ============================================
# BACKTEST ENGINE
# ============================================
def run_backtest(day: int = 1, max_timestamps: int = 10000):
    """Run backtest for a single day"""
    print(f"\n{'='*70}")
    print(f"RUNNING BACKTEST - DAY {day}")
    print(f"{'='*70}")
    
    price_file = f"prices_round_4_day_{day}.csv"
    trade_file = f"trades_round_4_day_{day}.csv"
    
    try:
        prices = pd.read_csv(price_file, delimiter=';')
        trades = pd.read_csv(trade_file, delimiter=';') if os.path.exists(trade_file) else pd.DataFrame()
    except:
        print(f"Could not load files for day {day}")
        return None
    
    timestamps = sorted(prices['timestamp'].unique())[:max_timestamps]
    
    cash = 1_000_000
    positions = defaultdict(int)
    trades_log = []
    
    class MockObs:
        def __init__(self):
            self.conversionObservations = {}
            self.plainValueObservations = {}
    
    print(f"Processing {len(timestamps)} timestamps...")
    
    for i, ts in enumerate(timestamps):
        if i % 2000 == 0:
            print(f"  Progress: {i}/{len(timestamps)}", end='\r')
        
        ts_prices = prices[prices['timestamp'] == ts]
        
        order_depths = {}
        for _, row in ts_prices.iterrows():
            product = row['product']
            od = OrderDepth()
            
            for level in range(1, 4):
                bid_p = row.get(f'bid_price_{level}', 0)
                bid_v = row.get(f'bid_volume_{level}', 0)
                ask_p = row.get(f'ask_price_{level}', 0)
                ask_v = row.get(f'ask_volume_{level}', 0)
                
                if pd.notna(bid_p) and pd.notna(bid_v) and bid_p > 0 and bid_v > 0:
                    od.buy_orders[int(bid_p)] = int(bid_v)
                if pd.notna(ask_p) and pd.notna(ask_v) and ask_p > 0 and ask_v > 0:
                    od.sell_orders[int(ask_p)] = -int(ask_v)
            
            order_depths[product] = od
        
        # Build conversion observations
        obs = MockObs()
        hydrogel_row = ts_prices[ts_prices['product'] == 'HYDROGEL_PACK']
        if len(hydrogel_row) > 0:
            class ConvObs:
                def __init__(self, price):
                    self.bidPrice = price - 5
                    self.askPrice = price + 5
                    self.transportFees = 1
                    self.importTariff = 0.5
                    self.exportTariff = 0.5
                    self.sugarPrice = 0
                    self.sunlightIndex = 0
            
            h_mid = (hydrogel_row.iloc[0]['bid_price_1'] + hydrogel_row.iloc[0]['ask_price_1']) / 2
            obs.conversionObservations = {'HYDROGEL_PACK': ConvObs(h_mid)}
        
        # Build market trades
        market_trades = {}
        if len(trades) > 0:
            ts_trades = trades[trades['timestamp'] == ts]
            for _, row in ts_trades.iterrows():
                product = row['symbol']
                trade = Trade(
                    symbol=row['symbol'],
                    price=int(row['price']),
                    quantity=int(row['quantity']),
                    buyer=row.get('buyer', '') if pd.notna(row.get('buyer', '')) else None,
                    seller=row.get('seller', '') if pd.notna(row.get('seller', '')) else None,
                    timestamp=ts
                )
                market_trades.setdefault(product, []).append(trade)
        
        state = TradingState(
            timestamp=ts,
            listings={},
            order_depths=order_depths,
            own_trades={},
            market_trades=market_trades,
            position=dict(positions),
            observations=obs
        )
        
        trader = Trader()
        try:
            result, conversions, _ = trader.run(state)
            
            for product, orders in result.items():
                for order in orders:
                    if product not in order_depths:
                        continue
                    
                    if order.quantity > 0:  # BUY
                        cost = order.price * order.quantity
                        if cash >= cost:
                            cash -= cost
                            positions[product] += order.quantity
                            trades_log.append({
                                'ts': ts, 'product': product, 'side': 'BUY',
                                'price': order.price, 'qty': order.quantity
                            })
                    else:  # SELL
                        vol = -order.quantity
                        if positions.get(product, 0) >= vol:
                            cash += order.price * vol
                            positions[product] -= vol
                            trades_log.append({
                                'ts': ts, 'product': product, 'side': 'SELL',
                                'price': order.price, 'qty': vol
                            })
        except Exception as e:
            if i < 5:
                print(f"  Error at ts={ts}: {e}")
            continue
    
    print("\n")
    
    # Calculate final P&L
    final_prices = {}
    final_ts_data = prices[prices['timestamp'] == timestamps[-1]]
    for _, row in final_ts_data.iterrows():
        product = row['product']
        bid = row.get('bid_price_1', 0)
        ask = row.get('ask_price_1', 0)
        if pd.notna(bid) and pd.notna(ask) and bid > 0 and ask > 0:
            final_prices[product] = (bid + ask) / 2
    
    position_value = 0
    for product, pos in positions.items():
        if pos != 0 and product in final_prices:
            position_value += pos * final_prices[product]
            print(f"  {product}: {pos} @ {final_prices[product]:.2f} = ${pos * final_prices[product]:,.0f}")
    
    total_value = cash + position_value
    pnl = total_value - 1_000_000
    
    print(f"\n{'='*70}")
    print(f"RESULTS - DAY {day}")
    print(f"{'='*70}")
    print(f"Final Cash: ${cash:,.2f}")
    print(f"Position Value: ${position_value:,.2f}")
    print(f"Total Portfolio: ${total_value:,.2f}")
    print(f"P&L: ${pnl:,.0f}")
    print(f"Return: {pnl / 1_000_000 * 100:.2f}%")
    print(f"Total Trades: {len(trades_log)}")
    
    if trades_log:
        pd.DataFrame(trades_log).to_csv(f'backtest_day_{day}.csv', index=False)
    
    return {'day': day, 'pnl': pnl, 'return': pnl / 1_000_000 * 100, 'trades': len(trades_log)}


# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    import os
    
    print("=" * 70)
    print("ROUND 4 BACKTEST - COMPLETE")
    print("=" * 70)
    
    results = []
    for day in [1, 2, 3]:
        result = run_backtest(day, max_timestamps=10000)
        if result:
            results.append(result)
    
    if results:
        print("\n" + "=" * 70)
        print("SUMMARY ACROSS ALL DAYS")
        print("=" * 70)
        
        total_pnl = sum(r['pnl'] for r in results)
        total_trades = sum(r['trades'] for r in results)
        
        print(f"\nTotal P&L: ${total_pnl:,.0f}")
        print(f"Total Trades: {total_trades}")
        
        print(f"\nDAY-WISE BREAKDOWN:")
        for r in results:
            print(f"  Day {r['day']}: ${r['pnl']:,.0f} ({r['return']:.2f}%) | {r['trades']} trades")