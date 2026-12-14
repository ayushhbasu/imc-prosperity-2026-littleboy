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
    # EXECUTION ENGINE (FINAL)
    # =========================
    def execute(self, product, m, fair, signal, pos, limit, flow_signal):

        orders = []

        signal = np.tanh(signal) * 2

        inv_skew = -0.05 * (pos / limit)
        micro_alpha = 0.1 * (m["micro"] - m["mid"]) * (1 - abs(m["imbalance"]))

        fair_adj = fair + signal + inv_skew + micro_alpha

        buy_edge = fair_adj - m["ask"]
        sell_edge = m["bid"] - fair_adj

        spread = m["spread"]

        base_size = int(5 + 10 * abs(signal))
        base_size = min(base_size, 20)

        aggression = min(1.5, abs(signal) / (spread + 1e-6))

        # flow-aware aggression
        if signal * flow_signal > 0:
            aggression *= 1.2

        # --- execution budget ---
        remaining = limit - pos if signal > 0 else limit + pos
        remaining = max(0, remaining)
        used = 0

        # --- aggressive ---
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

        # --- passive (queue aware) ---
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
        alpha = sum(np.sign(f) * min(abs(f), 20) for f in flows)
        return np.tanh(alpha / 40)

    # =========================
    # HYDROGEL (FINAL)
    # =========================
    def hydrogel(self, state):
        product = "HYDROGEL_PACK"
        od = state.order_depths.get(product)
        obs = state.observations.conversionObservations.get(product)

        if not od or not obs or not od.buy_orders or not od.sell_orders:
            return [], 0

        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)

        ex_bid = obs.bidPrice - obs.exportTariff - obs.transportFees
        ex_ask = obs.askPrice + obs.importTariff + obs.transportFees

        pos = state.position.get(product, 0)
        limit = self.POSITION_LIMITS[product]

        orders = []
        conversions = 0

        # arbitrage
        if best_bid > ex_ask + 1 and pos > -limit:
            size = min(self.CONVERSION_LIMIT, limit + pos)
            orders.append(Order(product, best_bid, -size))
            conversions = size

        elif best_ask < ex_bid - 1 and pos < limit:
            size = min(self.CONVERSION_LIMIT, limit - pos)
            orders.append(Order(product, best_ask, size))
            conversions = -size

        # inventory recycling
        if conversions == 0 and abs(pos) > 20:
            recycle = min(self.CONVERSION_LIMIT, abs(pos))
            conversions = -recycle if pos > 0 else recycle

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

        # HYDROGEL
        h_orders, conv = self.hydrogel(state)
        if h_orders:
            result["HYDROGEL_PACK"] = h_orders

        # UNDERLYING
        od_u = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not od_u:
            return result, conv, jsonpickle.encode(data)

        m_u = self.features(od_u)
        if not m_u:
            return result, conv, jsonpickle.encode(data)

        S = m_u["mid"]
        T = 4 / 252

        # history
        data["hist"].append(S)
        if len(data["hist"]) > 50:
            data["hist"].pop(0)

        returns = np.diff(data["hist"])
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

        return result, conv, jsonpickle.encode(data)