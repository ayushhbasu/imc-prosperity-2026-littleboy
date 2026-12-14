"""
Round 4 - Realistic Backtest with Counterparty Analysis
Includes: Slippage, transaction costs, position limits, early exit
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
# REALISTIC BACKTEST PARAMETERS
# ============================================
MAX_POSITION = 50           # Hard cap
MAX_TRADE_SIZE = 5          # Max units per trade
MIN_EDGE_THRESHOLD = 2.5    # Minimum edge to trade
SLIPPAGE = 0.5              # XIREC slippage per trade
TRANSACTION_COST = 0.001    # 0.1% fee
STOP_LOSS = -5000           # Stop trading after -$5k
EXIT_EARLY = 0.9            # Exit at 90% of round


# ============================================
# YOUR TRADER CLASS (Modified for backtest)
# ============================================
class Trader:

    STRIKES = [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]

    POSITION_LIMITS = {f"VEV_{k}": MAX_POSITION for k in STRIKES}
    POSITION_LIMITS["VELVETFRUIT_EXTRACT"] = MAX_POSITION
    POSITION_LIMITS["HYDROGEL_PACK"] = MAX_POSITION

    CONVERSION_LIMIT = MAX_TRADE_SIZE

    def __init__(self):
        self.trader_stats = defaultdict(lambda: {"flow": 0, "wins": 0, "losses": 0, "total_volume": 0})

    def analyze_counterparties(self, state: TradingState) -> dict:
        smart_flow = 0
        mark_flow = 0
        
        for product, trades in state.market_trades.items():
            od = state.order_depths.get(product)
            current_mid = 0
            if od and od.buy_orders and od.sell_orders:
                current_mid = (max(od.buy_orders.keys()) + min(od.sell_orders.keys())) / 2
            
            for trade in trades:
                if trade.buyer == "Mark":
                    mark_flow += trade.quantity
                if trade.seller == "Mark":
                    mark_flow -= trade.quantity
                
                trader = trade.buyer or trade.seller
                if trader and trader != "Mark":
                    stats = self.trader_stats[trader]
                    stats["total_volume"] += trade.quantity
                    
                    if current_mid > 0:
                        if trade.buyer == trader:
                            profitable = current_mid > trade.price
                        else:
                            profitable = current_mid < trade.price
                        
                        if profitable:
                            stats["wins"] = stats.get("wins", 0) + 1
                        else:
                            stats["losses"] = stats.get("losses", 0) + 1
        
        if abs(mark_flow) > 50:
            smart_flow = np.sign(mark_flow) * 0.6
        
        for trader, stats in self.trader_stats.items():
            total = stats.get("total_volume", 0)
            wins = stats.get("wins", 0)
            if total > 50 and wins / total > 0.55:
                flow = stats.get("flow", 0)
                smart_flow += np.sign(flow) * 0.2
        
        return {"smart_flow": max(-0.8, min(0.8, smart_flow)), "mark_flow": mark_flow}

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

    def bs_delta(self, S, K, T, sigma):
        if T <= 0:
            return 1 if S > K else 0
        try:
            d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
            return 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
        except:
            return 0.5

    def iv(self, price, S, K, T):
        if price <= 0 or S <= 0 or T <= 0:
            return 0.3
        sigma = 0.3
        for _ in range(10):
            try:
                price_est = self.bs_price(S, K, T, sigma)
                d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
                vega = S * math.sqrt(T) * (1 / math.sqrt(2 * math.pi)) * math.exp(-d1**2 / 2)
                if abs(vega) < 1e-6:
                    break
                sigma -= (price_est - price) / vega
                sigma = max(0.05, min(1.0, sigma))
            except:
                break
        return sigma

    def features(self, od: OrderDepth):
        if not od or not od.buy_orders or not od.sell_orders:
            return None

        bid = max(od.buy_orders.keys())
        ask = min(od.sell_orders.keys())
        bid_vol = od.buy_orders[bid]
        ask_vol = abs(od.sell_orders[ask])

        mid = (bid + ask) / 2
        spread = ask - bid
        total = bid_vol + ask_vol
        imbalance = (bid_vol - ask_vol) / total if total > 0 else 0
        micro = (bid * ask_vol + ask * bid_vol) / (total + 1e-6)

        return {
            "bid": bid, "ask": ask, "mid": mid, "spread": spread,
            "imbalance": imbalance, "micro": micro,
            "bid_vol": bid_vol, "ask_vol": ask_vol
        }

    def execute(self, product, m, fair, signal, pos, limit, flow_signal):
        orders = []
        signal = max(-1.5, min(1.5, signal))
        inv_skew = -0.03 * (pos / (limit + 1e-6))
        micro_alpha = 0.05 * (m["micro"] - m["mid"]) * (1 - abs(m["imbalance"]))
        fair_adj = fair + signal * 0.5 + inv_skew + micro_alpha
        buy_edge = fair_adj - m["ask"]
        sell_edge = m["bid"] - fair_adj
        base_size = max(3, min(8, int(5 + 5 * abs(signal))))
        
        if buy_edge > MIN_EDGE_THRESHOLD and pos < limit:
            size = min(base_size, limit - pos, m["ask_vol"], MAX_TRADE_SIZE)
            if size > 0:
                orders.append(Order(product, m["ask"], size))

        if sell_edge > MIN_EDGE_THRESHOLD and pos > -limit:
            size = min(base_size, limit + pos, m["bid_vol"], MAX_TRADE_SIZE)
            if size > 0:
                orders.append(Order(product, m["bid"], -size))

        return orders

    def smile_iv(self, K, S, strikes, ivs):
        if len(strikes) < 4 or np.std(ivs) < 0.01:
            return 0.3
        try:
            m = np.array([k / S for k in strikes])
            coeffs = np.polyfit(m, ivs, 2)
            val = coeffs[0] * (K / S) ** 2 + coeffs[1] * (K / S) + coeffs[2]
            atm_iv = ivs[len(ivs) // 2]
            return np.clip(val, atm_iv - 0.1, atm_iv + 0.1)
        except:
            return 0.3

    def update_traders(self, state, data):
        for product, trades in state.market_trades.items():
            for t in trades:
                trader = t.buyer or t.seller
                if trader is None:
                    continue
                stats = data["traders"].setdefault(trader, {"flow": 0.0})
                signed = t.quantity if t.buyer == trader else -t.quantity
                stats["flow"] = 0.95 * stats["flow"] + 0.05 * signed
                
                if trader not in self.trader_stats:
                    self.trader_stats[trader] = {"flow": 0, "wins": 0, "losses": 0, "total_volume": 0}
                self.trader_stats[trader]["flow"] = stats["flow"]

    def flow_alpha(self, data):
        mark_flow = data["traders"].get("Mark", {}).get("flow", 0)
        return np.tanh(mark_flow / 50)

    def hydrogel(self, state):
        product = "HYDROGEL_PACK"
        od = state.order_depths.get(product)
        if not od or not od.buy_orders or not od.sell_orders:
            return [], 0
        
        obs = None
        if state.observations:
            obs = state.observations.conversionObservations.get(product)
        
        if not obs:
            return [], 0

        best_bid = max(od.buy_orders.keys())
        best_ask = min(od.sell_orders.keys())

        ex_bid = obs.bidPrice - obs.exportTariff - obs.transportFees
        ex_ask = obs.askPrice + obs.importTariff + obs.transportFees

        pos = state.position.get(product, 0)
        limit = self.POSITION_LIMITS[product]

        orders = []
        conversions = 0

        if best_bid > ex_ask + MIN_EDGE_THRESHOLD + 0.5 and pos > -limit:
            size = min(self.CONVERSION_LIMIT, limit + pos)
            if size > 0:
                orders.append(Order(product, best_bid, -size))
                conversions = size

        elif best_ask < ex_bid - MIN_EDGE_THRESHOLD - 0.5 and pos < limit:
            size = min(self.CONVERSION_LIMIT, limit - pos)
            if size > 0:
                orders.append(Order(product, best_ask, size))
                conversions = -size

        return orders, conversions

    def run(self, state: TradingState):
        if state.traderData:
            try:
                data = json.loads(state.traderData)
            except:
                data = {"hist": [], "traders": {}}
        else:
            data = {"hist": [], "traders": {}}

        result = {}

        self.update_traders(state, data)
        flow_signal = self.flow_alpha(data)
        counterparty_info = self.analyze_counterparties(state)
        smart_flow = counterparty_info["smart_flow"]

        h_orders, conv = self.hydrogel(state)
        if h_orders:
            result["HYDROGEL_PACK"] = h_orders

        od_u = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not od_u or not od_u.buy_orders or not od_u.sell_orders:
            return result, conv, json.dumps(data)

        m_u = self.features(od_u)
        if not m_u:
            return result, conv, json.dumps(data)

        S = m_u["mid"]
        T = 4 / 252

        data["hist"].append(S)
        if len(data["hist"]) > 50:
            data["hist"].pop(0)

        if len(data["hist"]) >= 5:
            returns = np.diff(data["hist"])
            vol = np.std(returns) if len(returns) > 0 else 1
        else:
            vol = 1

        if len(data["hist"]) >= 10:
            mr_signal = -(S - np.mean(data["hist"][-10:])) / (vol + 1e-6)
            mr_signal = max(-0.5, min(0.5, mr_signal))
        else:
            mr_signal = 0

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

        if len(strikes) < 3:
            return result, conv, json.dumps(data)

        net_delta = 0
        total_pos = sum(abs(state.position.get(f"VEV_{k}", 0)) for k in self.STRIKES)
        risk_scale = max(0.3, 1 - total_pos / 1500)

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

            if abs(pos) > limit * 0.8:
                continue

            market_iv = self.iv(m["mid"], S, k, T)
            fair_iv = self.smile_iv(k, S, strikes, ivs)
            fair_price = self.bs_price(S, k, T, fair_iv)

            iv_diff = market_iv - fair_iv
            iv_signal = -np.tanh(iv_diff * 2) * 1.2

            signal = (0.5 * iv_signal + 0.2 * mr_signal + 0.3 * smart_flow) * risk_scale
            signal = max(-1, min(1, signal))

            orders = self.execute(product, m, fair_price, signal, pos, limit, flow_signal)

            if orders:
                result[product] = orders

            delta = self.bs_delta(S, k, T, fair_iv)
            net_delta += pos * delta

        return result, conv, json.dumps(data)


# ============================================
# REALISTIC BACKTEST ENGINE
# ============================================
def run_backtest(day: int = 1):
    print(f"\n{'='*70}")
    print(f"REALISTIC BACKTEST - DAY {day}")
    print(f"{'='*70}")
    
    price_file = f"prices_round_4_day_{day}.csv"
    trade_file = f"trades_round_4_day_{day}.csv"
    
    if not os.path.exists(price_file):
        print(f"File not found: {price_file}")
        return None
    
    prices = pd.read_csv(price_file, delimiter=';')
    trades = pd.read_csv(trade_file, delimiter=';') if os.path.exists(trade_file) else pd.DataFrame()
    timestamps = sorted(prices['timestamp'].unique())
    
    # Exit early
    max_ts = timestamps[-1]
    exit_ts = int(max_ts * EXIT_EARLY)
    
    cash = 1_000_000
    positions = defaultdict(int)
    trades_log = []
    total_pnl = 0
    stopped = False
    
    class MockObs:
        def __init__(self):
            self.conversionObservations = {}
            self.plainValueObservations = {}
    
    print(f"Processing {len(timestamps)} timestamps...")
    print(f"Exit at: {exit_ts} (early exit)")
    
    for i, ts in enumerate(timestamps):
        if total_pnl < STOP_LOSS and not stopped:
            print(f"\n  STOPPED at ts={ts} (loss limit ${total_pnl:,.0f})")
            stopped = True
        
        if stopped or ts > exit_ts:
            if ts > exit_ts and i % 5000 == 0:
                print(f"  Early exit at ts={ts}")
            break
        
        if i % 2000 == 0:
            print(f"  Progress: {i}/{len(timestamps)}", end='\r')
        
        ts_prices = prices[prices['timestamp'] == ts]
        
        # Build order depths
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
        
        # Build mock observations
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
            h_bid = hydrogel_row.iloc[0]['bid_price_1']
            h_ask = hydrogel_row.iloc[0]['ask_price_1']
            if pd.notna(h_bid) and pd.notna(h_ask) and h_bid > 0 and h_ask > 0:
                h_mid = (h_bid + h_ask) / 2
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
                    od = order_depths.get(product)
                    if not od:
                        continue
                    
                    # Realistic execution with slippage
                    if order.quantity > 0:  # BUY
                        best_ask = min(od.sell_orders.keys())
                        exec_price = best_ask + SLIPPAGE
                        cost = exec_price * order.quantity
                        fee = cost * TRANSACTION_COST
                        
                        if cash >= cost + fee:
                            cash -= cost + fee
                            positions[product] += order.quantity
                            trades_log.append({
                                'ts': ts, 'product': product, 'side': 'BUY',
                                'price': exec_price, 'qty': order.quantity
                            })
                    else:  # SELL
                        best_bid = max(od.buy_orders.keys())
                        exec_price = best_bid - SLIPPAGE
                        revenue = exec_price * abs(order.quantity)
                        fee = revenue * TRANSACTION_COST
                        
                        if positions.get(product, 0) >= abs(order.quantity):
                            cash += revenue - fee
                            positions[product] -= abs(order.quantity)
                            trades_log.append({
                                'ts': ts, 'product': product, 'side': 'SELL',
                                'price': exec_price, 'qty': abs(order.quantity)
                            })
            
            total_pnl = cash - 1_000_000
            
        except Exception as e:
            if i < 5:
                print(f"  Error at ts={ts}: {e}")
            continue
    
    print("\n")
    
    # Mark to market
    final_prices = {}
    final_ts_data = prices[prices['timestamp'] == min(max_ts, exit_ts)]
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
        pd.DataFrame(trades_log).to_csv(f'realistic_backtest_day_{day}.csv', index=False)
    
    return {'day': day, 'pnl': pnl, 'return': pnl / 1_000_000 * 100, 'trades': len(trades_log)}


# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    print("=" * 70)
    print("REALISTIC ROUND 4 BACKTEST")
    print("=" * 70)
    print(f"Max Position: {MAX_POSITION}")
    print(f"Max Trade Size: {MAX_TRADE_SIZE}")
    print(f"Min Edge: {MIN_EDGE_THRESHOLD}")
    print(f"Slippage: {SLIPPAGE}")
    print(f"Stop Loss: ${STOP_LOSS:+,}")
    print(f"Exit Early: {EXIT_EARLY*100:.0f}%")
    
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
        print(f"Average Return: {total_pnl / 3 / 10_000:.2f}%")
        for r in results:
            print(f"  Day {r['day']}: ${r['pnl']:,.0f} ({r['return']:.2f}%) | {r['trades']} trades")
        
        print("\n" + "=" * 70)
        print("EXPECTED LIVE PERFORMANCE")
        print("=" * 70)
        print(f"Based on realistic backtest, expected live PnL: ${total_pnl/3:.0f} per day")