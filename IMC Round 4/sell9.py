"""
Round 4 - "The More The Merrier"
Strategy: Learn from counterparty behavior, especially "Mark"
Products: HYDROGEL_PACK, VELVETFRUIT_EXTRACT, 10 VEV options
"""

from datamodel import OrderDepth, TradingState, Order, Trade
from typing import Dict, List
import numpy as np
import json
import math
from collections import defaultdict


class Trader:

    STRIKES = [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]

    POSITION_LIMITS = {f"VEV_{k}": 50 for k in STRIKES}  # Conservative
    POSITION_LIMITS["VELVETFRUIT_EXTRACT"] = 50
    POSITION_LIMITS["HYDROGEL_PACK"] = 50

    CONVERSION_LIMIT = 5

    # =========================
    # COUNTERPARTY ANALYSIS (ROUND 4 KEY FEATURE)
    # =========================
    def analyze_counterparties(self, state: TradingState) -> Dict:
        """
        Analyze market trades to identify profitable traders
        Returns: signal based on smart money activity
        """
        smart_flow = 0
        smart_traders = set()
        
        # Track trader performance
        for product, trades in state.market_trades.items():
            for trade in trades:
                # Record buyer and seller
                if trade.buyer:
                    self.trader_stats[trade.buyer]["total_volume"] += trade.quantity
                    self.trader_stats[trade.buyer]["buys"] += trade.quantity
                
                if trade.seller:
                    self.trader_stats[trade.seller]["total_volume"] += trade.quantity
                    self.trader_stats[trade.seller]["sells"] += trade.quantity
        
        # Identify "Mark" - known informed trader from problem statement
        mark_stats = self.trader_stats.get("Mark", {})
        mark_flow = mark_stats.get("buys", 0) - mark_stats.get("sells", 0)
        
        # Follow Mark's direction
        if abs(mark_flow) > 50:
            smart_flow = np.sign(mark_flow) * 0.5
        
        # Also look for other traders with high win rates
        for trader, stats in self.trader_stats.items():
            if trader == "Mark":
                continue
            total = stats.get("total_volume", 0)
            if total > 100:
                win_rate = stats.get("wins", 0) / total if total > 0 else 0.5
                if win_rate > 0.6:
                    smart_traders.add(trader)
        
        # Aggregate flow from smart traders
        for trader in smart_traders:
            stats = self.trader_stats.get(trader, {})
            flow = stats.get("buys", 0) - stats.get("sells", 0)
            smart_flow += np.sign(flow) * 0.2
        
        return {
            "smart_flow": max(-0.8, min(0.8, smart_flow)),
            "mark_flow": mark_flow,
            "active_traders": len(self.trader_stats)
        }

    # =========================
    # BLACK SCHOLES
    # =========================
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

    # =========================
    # FEATURES
    # =========================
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

    # =========================
    # EXECUTION ENGINE
    # =========================
    def execute(self, product, m, fair, signal, pos, limit):
        orders = []
        
        if abs(signal) < 0.3:
            return orders
        
        signal = max(-1, min(1, signal))
        inv_skew = -0.01 * (pos / (limit + 1e-6))
        fair_adj = fair + signal * 0.5 + inv_skew
        
        buy_edge = fair_adj - m["ask"]
        sell_edge = m["bid"] - fair_adj
        
        # Only trade with significant edge
        if buy_edge > 1.5 and pos < limit:
            size = min(5, limit - pos, m["ask_vol"])
            if size > 0:
                orders.append(Order(product, m["ask"], size))
        
        elif sell_edge > 1.5 and pos > -limit:
            size = min(5, limit + pos, m["bid_vol"])
            if size > 0:
                orders.append(Order(product, m["bid"], -size))
        
        return orders

    # =========================
    # SMILE
    # =========================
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

    # =========================
    # HYDROGEL ARBITRAGE WITH COUNTERPARTY SIGNAL
    # =========================
    def hydrogel(self, state, counterparty_signal):
        product = "HYDROGEL_PACK"
        od = state.order_depths.get(product)
        if not od:
            return [], 0
        
        obs = None
        if state.observations:
            obs = state.observations.conversionObservations.get(product)
        
        if not obs or not od.buy_orders or not od.sell_orders:
            return [], 0

        best_bid = max(od.buy_orders.keys())
        best_ask = min(od.sell_orders.keys())

        ex_bid = obs.bidPrice - obs.exportTariff - obs.transportFees
        ex_ask = obs.askPrice + obs.importTariff + obs.transportFees

        pos = state.position.get(product, 0)
        limit = self.POSITION_LIMITS[product]

        orders = []
        conversions = 0

        # Adjust threshold based on counterparty signal
        threshold = 2.5 - counterparty_signal * 1.5  # Follow smart money

        if best_bid > ex_ask + threshold and pos > -limit:
            size = min(self.CONVERSION_LIMIT, limit + pos)
            if size > 0:
                orders.append(Order(product, best_bid, -size))
                conversions = size

        elif best_ask < ex_bid - threshold and pos < limit:
            size = min(self.CONVERSION_LIMIT, limit - pos)
            if size > 0:
                orders.append(Order(product, best_ask, size))
                conversions = -size

        return orders, conversions

    # =========================
    # UPDATE TRADER STATS (LEARN FROM COUNTERPARTIES)
    # =========================
    def update_trader_stats(self, state):
        """Update win/loss tracking for each counterparty"""
        for product, trades in state.market_trades.items():
            # Get current prices for this product
            od = state.order_depths.get(product)
            if not od or not od.buy_orders or not od.sell_orders:
                continue
            
            current_mid = (max(od.buy_orders.keys()) + min(od.sell_orders.keys())) / 2
            
            for trade in trades:
                # Determine if buyer made profit
                if trade.buyer:
                    buyer_profit = current_mid > trade.price
                    if buyer_profit:
                        self.trader_stats[trade.buyer]["wins"] = self.trader_stats[trade.buyer].get("wins", 0) + 1
                    else:
                        self.trader_stats[trade.buyer]["losses"] = self.trader_stats[trade.buyer].get("losses", 0) + 1
                
                # Determine if seller made profit
                if trade.seller:
                    seller_profit = current_mid < trade.price
                    if seller_profit:
                        self.trader_stats[trade.seller]["wins"] = self.trader_stats[trade.seller].get("wins", 0) + 1
                    else:
                        self.trader_stats[trade.seller]["losses"] = self.trader_stats[trade.seller].get("losses", 0) + 1

    # =========================
    # MAIN
    # =========================
    def run(self, state: TradingState):
        # Initialize stats
        if not hasattr(self, 'trader_stats'):
            self.trader_stats = defaultdict(lambda: {"buys": 0, "sells": 0, "wins": 0, "losses": 0, "total_volume": 0})
        
        # Update trader stats with new trades
        self.update_trader_stats(state)
        
        # Analyze counterparties
        counterparty_info = self.analyze_counterparties(state)
        smart_flow = counterparty_info["smart_flow"]
        
        # Load persistent data
        data = json.loads(state.traderData) if state.traderData else {"hist": []}
        result = {}

        # ============================================================
        # HYDROGEL ARBITRAGE (with counterparty signal)
        # ============================================================
        h_orders, conv = self.hydrogel(state, smart_flow)
        if h_orders:
            result["HYDROGEL_PACK"] = h_orders

        # ============================================================
        # UNDERLYING
        # ============================================================
        od_u = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not od_u or not od_u.buy_orders or not od_u.sell_orders:
            return result, conv, json.dumps(data)

        m_u = self.features(od_u)
        if not m_u:
            return result, conv, json.dumps(data)

        S = m_u["mid"]
        T = 4 / 252  # 4 days to expiry

        # HISTORY
        data["hist"].append(S)
        if len(data["hist"]) > 50:
            data["hist"].pop(0)

        # Volatility
        if len(data["hist"]) >= 5:
            returns = np.diff(data["hist"])
            vol = np.std(returns) if len(returns) > 0 else 1
        else:
            vol = 1

        # Mean reversion (small)
        if len(data["hist"]) >= 10:
            mr_signal = -(S - np.mean(data["hist"][-10:])) / (vol + 1e-6)
            mr_signal = max(-0.3, min(0.3, mr_signal))
        else:
            mr_signal = 0

        # ============================================================
        # OPTIONS SURFACE
        # ============================================================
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

        if len(strikes) < 5:
            return result, conv, json.dumps(data)

        # ============================================================
        # OPTIONS LOOP (with counterparty signal)
        # ============================================================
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
            iv_signal = -np.tanh(iv_diff * 2) * 0.5

            # Combine signals: 60% IV, 20% mean reversion, 20% counterparty
            signal = 0.6 * iv_signal + 0.2 * mr_signal + 0.2 * smart_flow
            signal = max(-0.5, min(0.5, signal))

            orders = self.execute(product, m, fair_price, signal, pos, limit)

            if orders:
                result[product] = orders

        # ============================================================
        # NO UNDERLYING TRADING (TOO RISKY)
        # ============================================================
        # Removed to focus on arbitrage

        # Print counterparty insights (for debugging on IMC)
        # print(f"Timestamp {state.timestamp}: Mark flow={counterparty_info['mark_flow']}, Smart flow={smart_flow:.2f}")
        
        return result, conv, json.dumps(data)