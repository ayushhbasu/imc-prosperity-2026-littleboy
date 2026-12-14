"""
Round 4 Backtest - Conservative Strategy
No external dependencies, includes mock classes
"""

# ============================================
# MOCK CLASSES (Must be first)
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
# IMPORTS
# ============================================
import json
import numpy as np
import math
from collections import defaultdict
import pandas as pd
import os

# ============================================
# YOUR TRADER CLASS (PASTE HERE)
# ============================================
class Trader:

    STRIKES = [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]

    POSITION_LIMITS = {f"VEV_{k}": 300 for k in STRIKES}
    POSITION_LIMITS["VELVETFRUIT_EXTRACT"] = 200
    POSITION_LIMITS["HYDROGEL_PACK"] = 200

    CONVERSION_LIMIT = 10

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

    def execute(self, product, m, fair, signal, pos, limit):
        orders = []
        signal = max(-2, min(2, signal))
        inv_skew = -0.03 * (pos / (limit + 1e-6))
        fair_adj = fair + signal * 0.5 + inv_skew
        buy_edge = fair_adj - m["ask"]
        sell_edge = m["bid"] - fair_adj
        spread = m["spread"]
        base_size = max(3, min(10, int(5 + 5 * abs(signal))))

        if buy_edge > 2.0 and pos < limit:
            size = min(base_size, limit - pos, m["ask_vol"])
            if size > 0:
                orders.append(Order(product, m["ask"], size))

        if sell_edge > 2.0 and pos > -limit:
            size = min(base_size, limit + pos, m["bid_vol"])
            if size > 0:
                orders.append(Order(product, m["bid"], -size))

        if abs(m["imbalance"]) < 0.6:
            buy_px = m["bid"] + 1
            sell_px = m["ask"] - 1
            if buy_px < m["ask"] and pos < limit:
                size = min(5, limit - pos, m["bid_vol"])
                if size > 0:
                    orders.append(Order(product, buy_px, size))
            if sell_px > m["bid"] and pos > -limit:
                size = min(5, limit + pos, m["ask_vol"])
                if size > 0:
                    orders.append(Order(product, sell_px, -size))
        return orders

    def smile_iv(self, K, S, strikes, ivs):
        if len(strikes) < 4 or np.std(ivs) < 0.01:
            return 0.3
        m = np.array([k / S for k in strikes])
        coeffs = np.polyfit(m, ivs, 2)
        val = coeffs[0] * (K / S) ** 2 + coeffs[1] * (K / S) + coeffs[2]
        atm_iv = ivs[len(ivs) // 2]
        return np.clip(val, atm_iv - 0.1, atm_iv + 0.1)

    def update_traders(self, state, data):
        for trades in state.market_trades.values():
            for t in trades:
                trader = t.buyer or t.seller
                if trader is None:
                    continue
                stats = data["traders"].setdefault(trader, {"flow": 0.0})
                signed = t.quantity if t.buyer == trader else -t.quantity
                stats["flow"] = 0.95 * stats["flow"] + 0.05 * signed

    def flow_alpha(self, data):
        flows = [t["flow"] for t in data["traders"].values()]
        if not flows:
            return 0
        mark_01_flow = data["traders"].get("Mark 01", {}).get("flow", 0)
        return np.tanh(mark_01_flow / 50)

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
        return orders, conversions

    def run(self, state: TradingState):
        try:
            data = json.loads(state.traderData) if state.traderData else {"hist": [], "traders": {}}
        except:
            data = {"hist": [], "traders": {}}

        result = {}
        h_orders, conv = self.hydrogel(state)
        if h_orders:
            result["HYDROGEL_PACK"] = h_orders

        od_u = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not od_u:
            return result, conv, json.dumps(data)

        m_u = self.features(od_u)
        if not m_u:
            return result, conv, json.dumps(data)

        S = m_u["mid"]
        T = 4 / 252

        data["hist"].append(S)
        if len(data["hist"]) > 50:
            data["hist"].pop(0)

        returns = np.diff(data["hist"]) if len(data["hist"]) > 1 else [0]
        vol = np.std(returns) if len(returns) > 5 else 1
        mr_signal = -(S - np.mean(data["hist"])) / (vol + 1e-6)
        mr_signal = max(-1, min(1, mr_signal))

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

        self.update_traders(state, data)
        flow_signal = self.flow_alpha(data)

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
            iv_signal = -np.tanh(iv_diff * 3) * 1.5
            signal = 0.6 * iv_signal + 0.2 * mr_signal + 0.2 * flow_signal
            signal = max(-1.5, min(1.5, signal))
            orders = self.execute(product, m, fair_price, signal, pos, limit)
            if orders:
                result[product] = orders
            delta = self.bs_delta(S, k, T, fair_iv)
            net_delta += pos * delta

        pos_u = state.position.get("VELVETFRUIT_EXTRACT", 0)
        hedge_needed = int(-net_delta - pos_u)
        if abs(hedge_needed) > 15:
            size = min(abs(hedge_needed), 10)
            if hedge_needed > 0:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["ask"], size)]
            else:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["bid"], -size)]

        if abs(mr_signal) > 0.5 and abs(pos_u) < 150:
            size = min(5, 200 - abs(pos_u))
            if mr_signal > 0 and pos_u < 200:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["ask"], size)]
            elif mr_signal < 0 and pos_u > -200:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["bid"], -size)]

        return result, conv, json.dumps(data)


# ============================================
# BACKTEST ENGINE
# ============================================
def run_backtest(day: int = 1):
    print(f"\n{'='*70}")
    print(f"RUNNING BACKTEST - DAY {day}")
    print(f"{'='*70}")
    
    price_file = f"prices_round_4_day_{day}.csv"
    trade_file = f"trades_round_4_day_{day}.csv"
    
    if not os.path.exists(price_file):
        print(f"File not found: {price_file}")
        return None
    
    prices = pd.read_csv(price_file, delimiter=';')
    trades = pd.read_csv(trade_file, delimiter=';') if os.path.exists(trade_file) else pd.DataFrame()
    timestamps = sorted(prices['timestamp'].unique())
    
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
                    if order.quantity > 0:
                        cost = order.price * order.quantity
                        if cash >= cost:
                            cash -= cost
                            positions[product] += order.quantity
                            trades_log.append({'ts': ts, 'product': product, 'side': 'BUY',
                                              'price': order.price, 'qty': order.quantity})
                    else:
                        vol = -order.quantity
                        if positions.get(product, 0) >= vol:
                            cash += order.price * vol
                            positions[product] -= vol
                            trades_log.append({'ts': ts, 'product': product, 'side': 'SELL',
                                              'price': order.price, 'qty': vol})
        except Exception as e:
            if i < 5:
                print(f"  Error at ts={ts}: {e}")
            continue
    
    print("\n")
    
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
    print("=" * 70)
    print("ROUND 4 BACKTEST - CONSERVATIVE STRATEGY")
    print("=" * 70)
    
    results = []
    for day in [1, 2, 3]:
        result = run_backtest(day)
        if result:
            results.append(result)
    
    if results:
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        total_pnl = sum(r['pnl'] for r in results)
        total_trades = sum(r['trades'] for r in results)
        print(f"\nTotal P&L: ${total_pnl:,.0f}")
        print(f"Total Trades: {total_trades}")
        for r in results:
            print(f"  Day {r['day']}: ${r['pnl']:,.0f} ({r['return']:.2f}%) | {r['trades']} trades")