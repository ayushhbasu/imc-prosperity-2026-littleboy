from datamodel import OrderDepth, TradingState, Order, Trade
from typing import Dict, List
import numpy as np
import jsonpickle
import math
from collections import defaultdict


class Trader:

    STRIKES = [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]

    POSITION_LIMITS = {f"VEV_{k}": 300 for k in STRIKES}
    POSITION_LIMITS["VELVETFRUIT_EXTRACT"] = 200
    POSITION_LIMITS["HYDROGEL_PACK"] = 200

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
    # MAIN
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
        od_u = state.order_depths["VELVETFRUIT_EXTRACT"]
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