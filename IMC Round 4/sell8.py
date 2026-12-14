from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
import numpy as np
import jsonpickle
import math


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
            d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
            price_est = self.bs_price(S, K, T, sigma)
            vega = S * math.sqrt(T) * (1 / math.sqrt(2 * math.pi)) * math.exp(-d1**2 / 2)
            if vega < 1e-6:
                break
            sigma -= (price_est - price) / vega
            sigma = max(0.05, min(1.0, sigma))
        return sigma

    # =========================
    # FEATURES
    # =========================
    def features(self, od: OrderDepth):
        if not od.buy_orders or not od.sell_orders:
            return None

        bid = max(od.buy_orders)
        ask = min(od.sell_orders)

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
    # EXECUTION ENGINE (SAFE)
    # =========================
    def execute(self, product, m, fair, signal, pos, limit):

        orders = []

        # Clamp signal to avoid extreme moves
        signal = max(-2, min(2, signal))

        inv_skew = -0.03 * (pos / (limit + 1e-6))

        fair_adj = fair + signal * 0.5 + inv_skew

        buy_edge = fair_adj - m["ask"]
        sell_edge = m["bid"] - fair_adj

        spread = m["spread"]

        # Conservative sizing
        base_size = max(3, min(10, int(5 + 5 * abs(signal))))

        # --- AGGRESSIVE (only for very strong signals) ---
        if buy_edge > 2.0 and pos < limit:
            size = min(base_size, limit - pos, m["ask_vol"])
            if size > 0:
                orders.append(Order(product, m["ask"], size))

        if sell_edge > 2.0 and pos > -limit:
            size = min(base_size, limit + pos, m["bid_vol"])
            if size > 0:
                orders.append(Order(product, m["bid"], -size))

        # --- PASSIVE (safer) ---
        if abs(m["imbalance"]) < 0.6:  # Avoid toxic flow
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

    # =========================
    # SMILE (STABLE)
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
    # FLOW (SIMPLIFIED)
    # =========================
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
        # Follow Mark 01 specifically (smart money)
        mark_01_flow = data["traders"].get("Mark 01", {}).get("flow", 0)
        return np.tanh(mark_01_flow / 50)

    # =========================
    # HYDROGEL (ARBITRAGE ONLY - NO PASSIVE)
    # =========================
    def hydrogel(self, state):
        product = "HYDROGEL_PACK"
        od = state.order_depths.get(product)
        obs = state.observations.conversionObservations.get(product)

        if not od or not obs or not od.buy_orders or not od.sell_orders:
            return [], 0

        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)

        # Calculate external prices AFTER fees
        ex_bid = obs.bidPrice - obs.exportTariff - obs.transportFees
        ex_ask = obs.askPrice + obs.importTariff + obs.transportFees

        pos = state.position.get(product, 0)
        limit = self.POSITION_LIMITS[product]

        orders = []
        conversions = 0

        # ARBITRAGE ONLY - NO PASSIVE QUOTING
        # Sell local when local bid > external ask
        if best_bid > ex_ask + 1 and pos > -limit:
            size = min(self.CONVERSION_LIMIT, limit + pos)
            if size > 0:
                orders.append(Order(product, best_bid, -size))
                conversions = size

        # Buy local when local ask < external bid
        elif best_ask < ex_bid - 1 and pos < limit:
            size = min(self.CONVERSION_LIMIT, limit - pos)
            if size > 0:
                orders.append(Order(product, best_ask, size))
                conversions = -size

        # NO PASSIVE QUOTING - it causes losses!

        return orders, conversions

    # =========================
    # MAIN
    # =========================
    def run(self, state: TradingState):

        data = jsonpickle.decode(state.traderData) if state.traderData else {
            "hist": [],
            "traders": {}
        }

        result = {}

        # ============================================================
        # HYDROGEL (ARBITRAGE ONLY)
        # ============================================================
        h_orders, conv = self.hydrogel(state)
        if h_orders:
            result["HYDROGEL_PACK"] = h_orders

        # ============================================================
        # UNDERLYING
        # ============================================================
        od_u = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not od_u:
            return result, conv, jsonpickle.encode(data)

        m_u = self.features(od_u)
        if not m_u:
            return result, conv, jsonpickle.encode(data)

        S = m_u["mid"]
        T = 4 / 252

        # HISTORY
        data["hist"].append(S)
        if len(data["hist"]) > 50:
            data["hist"].pop(0)

        returns = np.diff(data["hist"])
        vol = np.std(returns) if len(returns) > 5 else 1

        # Mean reversion signal (conservative)
        mr_signal = -(S - np.mean(data["hist"])) / (vol + 1e-6)
        mr_signal = max(-1, min(1, mr_signal))  # Clamp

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

        # ============================================================
        # FLOW SIGNAL
        # ============================================================
        self.update_traders(state, data)
        flow_signal = self.flow_alpha(data)

        net_delta = 0

        # ============================================================
        # OPTIONS LOOP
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

            market_iv = self.iv(m["mid"], S, k, T)
            fair_iv = self.smile_iv(k, S, strikes, ivs)

            fair_price = self.bs_price(S, k, T, fair_iv)

            iv_diff = market_iv - fair_iv
            # Signal: sell when overpriced (iv_diff > 0), buy when underpriced
            iv_signal = -np.tanh(iv_diff * 3) * 1.5

            # Combine signals (conservative weighting)
            signal = 0.6 * iv_signal + 0.2 * mr_signal + 0.2 * flow_signal
            signal = max(-1.5, min(1.5, signal))  # Clamp

            orders = self.execute(product, m, fair_price, signal, pos, limit)

            if orders:
                result[product] = orders

            delta = self.bs_delta(S, k, T, fair_iv)
            net_delta += pos * delta

        # ============================================================
        # DELTA HEDGE (REDUCED)
        # ============================================================
        pos_u = state.position.get("VELVETFRUIT_EXTRACT", 0)
        hedge_needed = int(-net_delta - pos_u)

        # Only hedge large deltas (reduced frequency)
        if abs(hedge_needed) > 15:
            size = min(abs(hedge_needed), 10)  # Smaller hedge size
            if hedge_needed > 0:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["ask"], size)]
            else:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["bid"], -size)]

        # ============================================================
        # UNDERLYING MEAN REVERSION (SMALL ONLY)
        # ============================================================
        if abs(mr_signal) > 0.5 and abs(pos_u) < 150:
            size = min(5, 200 - abs(pos_u))
            if mr_signal > 0 and pos_u < 200:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["ask"], size)]
            elif mr_signal < 0 and pos_u > -200:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["bid"], -size)]

        return result, conv, jsonpickle.encode(data)