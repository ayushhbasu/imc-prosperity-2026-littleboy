from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
import numpy as np
import jsonpickle
import math
from collections import deque


class Trader:

    STRIKES = [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]

    POSITION_LIMITS = {f"VEV_{k}": 300 for k in STRIKES}
    POSITION_LIMITS["VELVETFRUIT_EXTRACT"] = 200
    POSITION_LIMITS["HYDROGEL_PACK"] = 200

    CONVERSION_LIMIT = 10

    def __init__(self):
        self.mark01_flow = 0.0
        self.mark01_trades = deque(maxlen=30)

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
        if price <= 0 or S <= 0:
            return 0.3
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

        return {
            "bid": bid, "ask": ask, "mid": mid, "spread": spread,
            "imbalance": imbalance,
            "bid_vol": bid_vol, "ask_vol": ask_vol
        }

    def execute(self, product, m, fair, signal, pos, limit):
        orders = []
        signal = max(-1.5, min(1.5, signal))
        
        inv_skew = -0.02 * (pos / (limit + 1e-6))
        fair_adj = fair + signal * 0.3 + inv_skew

        buy_edge = fair_adj - m["ask"]
        sell_edge = m["bid"] - fair_adj

        # Smaller, more conservative sizes
        base_size = max(2, min(5, int(3 + 2 * abs(signal))))

        # Only trade if edge is significant and we have room
        if buy_edge > 1.5 and pos < limit:
            size = min(base_size, limit - pos, m["ask_vol"])
            if size > 0:
                orders.append(Order(product, m["ask"], size))

        if sell_edge > 1.5 and pos > -limit:
            size = min(base_size, limit + pos, m["bid_vol"])
            if size > 0:
                orders.append(Order(product, m["bid"], -size))

        # Very passive quoting only
        if abs(m["imbalance"]) < 0.7:
            buy_px = m["bid"] + 1
            sell_px = m["ask"] - 1

            if buy_px < m["ask"] and pos < limit:
                size = min(2, limit - pos, m["bid_vol"])
                if size > 0:
                    orders.append(Order(product, buy_px, size))

            if sell_px > m["bid"] and pos > -limit:
                size = min(2, limit + pos, m["ask_vol"])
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

    # FIXED: Correctly track Mark 01 from market_trades
    def update_mark01(self, state: TradingState):
        """Track Mark 01's net flow from market trades"""
        for symbol, trades in state.market_trades.items():
            for trade in trades:
                if trade.buyer == "Mark 01":
                    self.mark01_flow = 0.9 * self.mark01_flow + 0.1 * trade.quantity
                    self.mark01_trades.append(trade.quantity)
                elif trade.seller == "Mark 01":
                    self.mark01_flow = 0.9 * self.mark01_flow + 0.1 * (-trade.quantity)
                    self.mark01_trades.append(-trade.quantity)

    def mark01_alpha(self) -> float:
        """Return alpha signal from Mark 01 flow"""
        if len(self.mark01_trades) < 3:
            return 0.0
        
        alpha = np.tanh(self.mark01_flow / 25.0)
        
        # Fade if extended
        recent = list(self.mark01_trades)[-10:]
        if len(recent) >= 5:
            recent_avg = np.mean(recent)
            if abs(recent_avg) > 40:
                alpha = alpha * 0.6
                
        return max(-0.8, min(0.8, alpha))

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

        # Pure arbitrage only - wider threshold
        if best_bid > ex_ask + 2 and pos > -limit:
            size = min(self.CONVERSION_LIMIT, limit + pos)
            if size > 0:
                orders.append(Order(product, best_bid, -size))
                conversions = size

        elif best_ask < ex_bid - 2 and pos < limit:
            size = min(self.CONVERSION_LIMIT, limit - pos)
            if size > 0:
                orders.append(Order(product, best_ask, size))
                conversions = -size

        return orders, conversions

    def run(self, state: TradingState):

        data = jsonpickle.decode(state.traderData) if state.traderData else {
            "hist": []
        }

        result = {}

        # FIXED: Track Mark 01 correctly
        self.update_mark01(state)
        flow_signal = self.mark01_alpha()

        # Hydrogel arbitrage
        h_orders, conv = self.hydrogel(state)
        if h_orders:
            result["HYDROGEL_PACK"] = h_orders

        # Underlying
        od_u = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not od_u:
            return result, conv, jsonpickle.encode(data)

        m_u = self.features(od_u)
        if not m_u:
            return result, conv, jsonpickle.encode(data)

        S = m_u["mid"]
        T = 4 / 252

        # History for mean reversion (weaker signal)
        data["hist"].append(S)
        if len(data["hist"]) > 30:
            data["hist"].pop(0)

        if len(data["hist"]) > 5:
            returns = np.diff(data["hist"])
            vol = np.std(returns) if len(returns) > 0 else 1
            mr_signal = -(S - np.mean(data["hist"])) / (vol + 1e-6)
            mr_signal = max(-0.5, min(0.5, mr_signal))  # WEAKER signal
        else:
            mr_signal = 0.0

        # Options surface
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

        net_delta = 0

        # Options loop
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

            # Skip if at limit
            if abs(pos) >= limit * 0.9:
                continue

            market_iv = self.iv(m["mid"], S, k, T)
            fair_iv = self.smile_iv(k, S, strikes, ivs)

            fair_price = self.bs_price(S, k, T, fair_iv)

            iv_diff = market_iv - fair_iv
            iv_signal = -np.tanh(iv_diff * 4) * 1.2

            # Combine signals (flow is small)
            signal = 0.7 * iv_signal + 0.15 * mr_signal + 0.15 * flow_signal
            signal = max(-1.2, min(1.2, signal))

            orders = self.execute(product, m, fair_price, signal, pos, limit)

            if orders:
                result[product] = orders

            # Track delta for hedging (but hedge less aggressively)
            delta = self.bs_delta(S, k, T, fair_iv)
            net_delta += pos * delta

        # FIXED: Hedge less aggressively - only if delta is large
        pos_u = state.position.get("VELVETFRUIT_EXTRACT", 0)
        hedge_needed = int(-net_delta - pos_u)

        # Only hedge if delta is significant (reduces churn)
        if abs(hedge_needed) > 25:
            size = min(abs(hedge_needed), 8)  # Smaller hedge size
            if hedge_needed > 0 and pos_u < self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"]:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["ask"], size)]
            elif hedge_needed < 0 and pos_u > -self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"]:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["bid"], -size)]

        # NO underlying mean reversion trading - it fights options delta hedge

        return result, conv, jsonpickle.encode(data)