from datamodel import OrderDepth, TradingState, Order, Trade
from typing import Dict, List, Tuple, Optional
import numpy as np
import jsonpickle
import math
import pandas as pd
from collections import defaultdict
import os


class Trader:

    STRIKES = [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]

    POSITION_LIMITS = {f"VEV_{k}": 300 for k in STRIKES}
    POSITION_LIMITS["VELVETFRUIT_EXTRACT"] = 200
    POSITION_LIMITS["HYDROGEL_PACK"] = 200

    # Backtest mode flag
    BACKTEST_MODE = False
    BACKTEST_DATA = None
    BACKTEST_INDEX = 0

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

    def bs_vega(self, S, K, T, sigma):
        if T <= 0:
            return 0.0
        d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
        return S * math.sqrt(T) * (1 / math.sqrt(2 * math.pi)) * math.exp(-d1**2 / 2)

    def iv(self, price, S, K, T):
        if price <= 0 or S <= 0:
            return 0.30
        sigma = 0.3
        for _ in range(15):
            price_est = self.bs_price(S, K, T, sigma)
            vega = self.bs_vega(S, K, T, sigma)
            if vega < 1e-6:
                break
            sigma -= (price_est - price) / vega
            sigma = max(0.05, min(1.5, sigma))
        return sigma

    # =========================
    # FEATURES
    # =========================
    def features(self, od: OrderDepth):
        bid = max(od.buy_orders)
        ask = min(od.sell_orders)
        bid_vol = od.buy_orders[bid]
        ask_vol = abs(od.sell_orders[ask])

        mid = (bid + ask) / 2
        spread = ask - bid

        total = bid_vol + ask_vol
        imbalance = (bid_vol - ask_vol) / total if total else 0

        micro = (bid * ask_vol + ask * bid_vol) / (total + 1e-6)

        return bid, ask, mid, spread, imbalance, micro, bid_vol, ask_vol

    # =========================
    # EMA
    # =========================
    def ema(self, arr, alpha=0.2):
        if not arr:
            return None
        e = arr[0]
        for x in arr[1:]:
            e = alpha * x + (1 - alpha) * e
        return e

    # =========================
    # VOL SMILE
    # =========================
    def fit_smile(self, strikes, ivs, S):
        if len(strikes) < 3:
            return None
        m = np.array([k / S for k in strikes])
        return np.polyfit(m, ivs, 2)

    def smile_iv(self, coeffs, K, S):
        m = K / S
        return np.clip(coeffs[0] * m * m + coeffs[1] * m + coeffs[2], 0.05, 0.8)

    # =========================
    # COUNTERPARTY ENGINE
    # =========================
    def update_traders(self, state, data, mid_prices):
        for product, trades in state.market_trades.items():
            for t in trades:
                trader = t.buyer or t.seller
                if trader is None:
                    continue

                stats = data["traders"].setdefault(trader, {
                    "flow": 0,
                    "aggr": 0,
                    "passive": 0,
                    "impact": 0,
                    "streak": 0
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

                # streak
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

    # =========================
    # EXECUTION
    # =========================
    def execute(self, product, bid, ask, mid, spread, fair, signal, pos, limit):
        orders = []

        inventory_skew = -0.002 * pos
        fair_adj = fair + signal + inventory_skew

        buy_edge = fair_adj - ask
        sell_edge = bid - fair_adj

        size = int(10 + 30 * np.tanh(abs(signal)))

        # aggressive
        if buy_edge > 1:
            qty = min(size, limit - pos)
            if qty > 0:
                orders.append(Order(product, ask, qty))

        elif sell_edge > 1:
            qty = min(size, limit + pos)
            if qty > 0:
                orders.append(Order(product, bid, -qty))

        # passive
        else:
            buy_px = int(fair_adj - spread / 2)
            sell_px = int(fair_adj + spread / 2)

            if pos < limit:
                orders.append(Order(product, buy_px, size))

            if pos > -limit:
                orders.append(Order(product, sell_px, -size))

        return orders

    # =========================
    # BACKTEST METHODS
    # =========================
    @classmethod
    def load_backtest_data(cls, day: int):
        """Load price and trade data for backtesting"""
        price_file = f"prices_round_4_day_{day}.csv"
        trade_file = f"trades_round_4_day_{day}.csv"
        
        if not os.path.exists(price_file) or not os.path.exists(trade_file):
            print(f"Files for day {day} not found")
            return None
        
        prices_df = pd.read_csv(price_file, delimiter=';')
        trades_df = pd.read_csv(trade_file, delimiter=';') if os.path.exists(trade_file) else pd.DataFrame()
        
        return {
            'prices': prices_df,
            'trades': trades_df,
            'day': day
        }
    
    @classmethod
    def run_backtest(cls, day: int = 1):
        """Run backtest on historical data"""
        print(f"\n{'='*70}")
        print(f"RUNNING BACKTEST FOR ROUND 4 - DAY {day}")
        print(f"{'='*70}")
        
        data = cls.load_backtest_data(day)
        if data is None:
            return None
        
        prices_df = data['prices']
        trades_df = data['trades']
        
        # Group by timestamp
        timestamps = sorted(prices_df['timestamp'].unique())
        
        # Initialize tracking
        positions = defaultdict(int)
        pnl = 0
        trades_log = []
        cash = 1_000_000
        
        # Process each timestamp
        for i, ts in enumerate(timestamps):
            if i % 1000 == 0:
                print(f"  Progress: {i}/{len(timestamps)} timestamps, Cash: ${cash:,.0f}", end='\r')
            
            ts_prices = prices_df[prices_df['timestamp'] == ts]
            ts_trades = trades_df[trades_df['timestamp'] == ts] if len(trades_df) > 0 else pd.DataFrame()
            
            # Build order depth from price data
            order_depths = {}
            for _, row in ts_prices.iterrows():
                product = row['product']
                bid_price = row['bid_price_1']
                ask_price = row['ask_price_1']
                bid_vol = row['bid_volume_1']
                ask_vol = row['ask_volume_1']
                
                # Create OrderDepth object
                od = OrderDepth()
                if bid_price > 0:
                    od.buy_orders[bid_price] = bid_vol
                if ask_price > 0:
                    od.sell_orders[ask_price] = -ask_vol
                order_depths[product] = od
            
            # Build market trades
            market_trades = {}
            for _, row in ts_trades.iterrows():
                product = row['symbol']
                trade = Trade(
                    symbol=row['symbol'],
                    price=row['price'],
                    quantity=row['quantity'],
                    buyer=row['buyer'] if pd.notna(row['buyer']) else None,
                    seller=row['seller'] if pd.notna(row['seller']) else None,
                    timestamp=ts
                )
                market_trades.setdefault(product, []).append(trade)
            
            # Create TradingState for this timestamp
            state = TradingState(
                timestamp=ts,
                listings={},
                order_depths=order_depths,
                own_trades={},
                market_trades=market_trades,
                position=dict(positions),
                observations=None
            )
            
            # Run trader
            trader = Trader()
            result, conversions, trader_data = trader.run(state)
            
            # Process orders and update positions
            for product, orders in result.items():
                for order in orders:
                    if order.quantity > 0:  # BUY
                        if product in order_depths:
                            price = order.price
                            cash -= price * order.quantity
                            positions[product] = positions.get(product, 0) + order.quantity
                            trades_log.append({
                                'timestamp': ts,
                                'product': product,
                                'side': 'BUY',
                                'price': price,
                                'quantity': order.quantity
                            })
                    else:  # SELL
                        if product in order_depths:
                            price = order.price
                            cash += price * abs(order.quantity)
                            positions[product] = positions.get(product, 0) - abs(order.quantity)
                            trades_log.append({
                                'timestamp': ts,
                                'product': product,
                                'side': 'SELL',
                                'price': price,
                                'quantity': abs(order.quantity)
                            })
        
        print("\n")  # New line after progress
        
        # Calculate final PnL
        print(f"\n{'='*70}")
        print(f"BACKTEST RESULTS - DAY {day}")
        print(f"{'='*70}")
        print(f"\nFinal Cash: ${cash:,.2f}")
        print(f"Total P&L: ${cash - 1_000_000:,.0f}")
        print(f"Return: {(cash - 1_000_000) / 1_000_000 * 100:.2f}%")
        print(f"Total Trades: {len(trades_log)}")
        
        # Product-wise breakdown
        print(f"\nFINAL POSITIONS:")
        for product, pos in positions.items():
            if pos != 0:
                print(f"  {product}: {pos}")
        
        # Export results
        trade_df = pd.DataFrame(trades_log)
        if len(trade_df) > 0:
            trade_df.to_csv(f'backtest_results_day_{day}.csv', index=False)
            print(f"\nTrade log exported to: backtest_results_day_{day}.csv")
        
        return {
            'cash': cash,
            'pnl': cash - 1_000_000,
            'return': (cash - 1_000_000) / 1_000_000 * 100,
            'trades': len(trades_log),
            'positions': dict(positions)
        }

    # =========================
    # MAIN TRADING LOOP (Original for live)
    # =========================
    def run(self, state: TradingState):
        data = jsonpickle.decode(state.traderData) if state.traderData else {
            "hist": {},
            "iv_hist": {},
            "traders": {}
        }

        result = {}
        mid_prices = {}

        # =========================
        # UNDERLYING
        # =========================
        od_u = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not od_u or not od_u.buy_orders or not od_u.sell_orders:
            return result, 0, jsonpickle.encode(data)
        
        bid_u, ask_u, S, spread_u, imb, micro, _, _ = self.features(od_u)
        mid_prices["VELVETFRUIT_EXTRACT"] = S

        T = 4 / 252

        hist = data["hist"].setdefault("UNDER", [])
        hist.append(S)
        if len(hist) > 50:
            hist.pop(0)

        ema_u = self.ema(hist)
        mr_alpha = -(S - ema_u) if ema_u else 0

        # =========================
        # OPTIONS IV SURFACE
        # =========================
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

        # =========================
        # COUNTERPARTY UPDATE
        # =========================
        self.update_traders(state, data, mid_prices)
        flow_alpha = self.flow_alpha(data)

        # =========================
        # OPTIONS LOOP
        # =========================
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

            iv_alpha = - (iv_dev - np.mean(hist_iv)) if len(hist_iv) > 5 else 0

            # FINAL SIGNAL
            signal = 8 * iv_alpha + 10 * flow_alpha + 0.05 * mr_alpha

            orders = self.execute(
                product, bid, ask, mid, spread,
                fair_price, signal, pos, limit
            )

            if orders:
                result[product] = orders

        # =========================
        # UNDERLYING TRADE
        # =========================
        pos_u = state.position.get("VELVETFRUIT_EXTRACT", 0)

        if abs(mr_alpha) > 2:
            size = int(20 + 20 * np.tanh(abs(mr_alpha)))

            if mr_alpha > 0:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", ask_u, size)]
            else:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", bid_u, -size)]

        return result, 0, jsonpickle.encode(data)


# ============================================================================
# RUN BACKTEST WHEN SCRIPT EXECUTED DIRECTLY
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("IMC PROSPERITY ROUND 4 - BACKTEST MODE")
    print("=" * 70)
    
    results = []
    for day in [1, 2, 3]:
        result = Trader.run_backtest(day)
        if result:
            results.append(result)
    
    if results:
        print("\n" + "=" * 70)
        print("SUMMARY ACROSS ALL DAYS")
        print("=" * 70)
        
        total_pnl = sum(r['pnl'] for r in results)
        total_trades = sum(r['trades'] for r in results)
        
        print(f"\nTotal P&L Across Days: ${total_pnl:,.0f}")
        print(f"Average Return: {total_pnl / len(results) / 10_000:.1f}%")
        print(f"Total Trades: {total_trades}")
        
        # Day-wise breakdown
        print(f"\nDAY-WISE BREAKDOWN:")
        for r in results:
            print(f"  Day {r.get('day', '?')}: P&L = ${r['pnl']:,.0f} ({r['return']:.2f}%) | Trades = {r['trades']}")