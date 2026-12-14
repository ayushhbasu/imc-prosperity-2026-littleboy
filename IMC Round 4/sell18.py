from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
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
        self.price_history = deque(maxlen=20)

    # ========== SIMPLE BLACK-SCHOLES (no IV guesswork) ==========
    def bs_price(self, S, K, T, sigma):
        if T <= 0:
            return max(0, S - K)
        d1 = (math.log(S / K) + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
        return S * N(d1) - K * N(d2)

    def bs_vega(self, S, K, T, sigma):
        if T <= 0:
            return 0
        d1 = (math.log(S / K) + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
        return S * math.sqrt(T) * (1 / math.sqrt(2 * math.pi)) * math.exp(-d1 * d1 / 2)

    # ========== SIMPLE IV (Newton-Raphson, stable) ==========
    def iv(self, price, S, K, T):
        if price <= 0:
            return 0.2
        sigma = 0.3
        for _ in range(15):
            price_est = self.bs_price(S, K, T, sigma)
            vega = self.bs_vega(S, K, T, sigma)
            if vega < 1e-8:
                break
            diff = price_est - price
            sigma -= diff / vega
            sigma = max(0.05, min(1.5, sigma))
            if abs(diff) < 1e-6:
                break
        return sigma

    # ========== SIMPLE FEATURES ==========
    def features(self, od: OrderDepth):
        if not od.buy_orders or not od.sell_orders:
            return None

        bid = max(od.buy_orders)
        ask = min(od.sell_orders)
        bid_vol = od.buy_orders[bid]
        ask_vol = abs(od.sell_orders[ask])
        mid = (bid + ask) / 2

        return {"bid": bid, "ask": ask, "mid": mid, "bid_vol": bid_vol, "ask_vol": ask_vol}

    # ========== SIMPLE EXECUTION (ONLY AGGRESSIVE WHEN HIGH CONFIDENCE) ==========
    def execute(self, product, m, fair, signal, pos, limit):
        orders = []
        signal = max(-1, min(1, signal))
        
        # Only trade if signal is significant
        if abs(signal) < 0.3:
            return orders
            
        inv_skew = -0.015 * (pos / (limit + 1e-6))
        fair_adj = fair + signal * 0.5 + inv_skew

        buy_edge = fair_adj - m["ask"]
        sell_edge = m["bid"] - fair_adj

        # Larger edge threshold
        if buy_edge > 2.5 and pos < limit:
            size = min(5, limit - pos, m["ask_vol"])
            if size > 0:
                orders.append(Order(product, m["ask"], size))

        if sell_edge > 2.5 and pos > -limit:
            size = min(5, limit + pos, m["bid_vol"])
            if size > 0:
                orders.append(Order(product, m["bid"], -size))

        return orders

    # ========== MARK 01 TRACKING (FIXED) ==========
    def update_mark01(self, state: TradingState):
        for trades in state.market_trades.values():
            for t in trades:
                if t.buyer == "Mark 01":
                    self.mark01_flow = 0.9 * self.mark01_flow + 0.1 * t.quantity
                    self.mark01_trades.append(t.quantity)
                elif t.seller == "Mark 01":
                    self.mark01_flow = 0.9 * self.mark01_flow + 0.1 * (-t.quantity)
                    self.mark01_trades.append(-t.quantity)

    def mark01_alpha(self):
        if len(self.mark01_trades) < 5:
            return 0
        alpha = self.mark01_flow / 30.0
        alpha = max(-0.5, min(0.5, alpha))
        return alpha

    # ========== HYDROGEL (PROFITABLE - KEEP) ==========
    def hydrogel(self, state):
        product = "HYDROGEL_PACK"
        od = state.order_depths.get(product)
        obs = state.observations.conversionObservations.get(product)

        if not od or not obs:
            return [], 0

        best_bid = max(od.buy_orders) if od.buy_orders else None
        best_ask = min(od.sell_orders) if od.sell_orders else None
        if best_bid is None or best_ask is None:
            return [], 0

        ex_bid = obs.bidPrice - obs.exportTariff - obs.transportFees
        ex_ask = obs.askPrice + obs.importTariff + obs.transportFees

        pos = state.position.get(product, 0)
        limit = self.POSITION_LIMITS[product]

        orders = []
        conversions = 0

        # Arbitrage: sell local if local bid > external ask
        if best_bid > ex_ask + 1 and pos > -limit:
            size = min(self.CONVERSION_LIMIT, limit + pos)
            if size > 0:
                orders.append(Order(product, best_bid, -size))
                conversions = size

        # Arbitrage: buy local if local ask < external bid
        elif best_ask < ex_bid - 1 and pos < limit:
            size = min(self.CONVERSION_LIMIT, limit - pos)
            if size > 0:
                orders.append(Order(product, best_ask, size))
                conversions = -size

        return orders, conversions

    # ========== MAIN RUN ==========
    def run(self, state: TradingState):

        data = jsonpickle.decode(state.traderData) if state.traderData else {}
        result = {}

        # 1. HYDROGEL (profit center)
        h_orders, conv = self.hydrogel(state)
        if h_orders:
            result["HYDROGEL_PACK"] = h_orders

        # 2. Get underlying price
        od_u = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not od_u:
            return result, conv, jsonpickle.encode(data)

        m_u = self.features(od_u)
        if not m_u:
            return result, conv, jsonpickle.encode(data)

        S = m_u["mid"]
        T = 4 / 252

        # 3. Track Mark 01
        self.update_mark01(state)
        flow_signal = self.mark01_alpha()

        # 4. SIMPLE: Use a constant 30% IV for ALL options (no smile fitting)
        # This prevents the mispricing that was killing you
        CONSTANT_IV = 0.32  # Slightly above ATM
        
        net_delta = 0

        # 5. Options loop - SIMPLE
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

            # Skip if near limit
            if abs(pos) > limit * 0.85:
                continue

            # Market IV from current price
            market_iv = self.iv(m["mid"], S, k, T)
            
            # Fair IV = constant (no curve fitting errors)
            fair_iv = CONSTANT_IV + 0.05 * abs(k - S) / S  # Slight skew
            fair_iv = max(0.2, min(0.5, fair_iv))

            fair_price = self.bs_price(S, k, T, fair_iv)

            # Signal: sell if market IV > fair IV (overpriced)
            iv_diff = market_iv - fair_iv
            signal = -iv_diff * 3  # Negative: sell overpriced
            signal = max(-1, min(1, signal))
            
            # Add Mark 01 flow (small weight)
            signal = 0.85 * signal + 0.15 * flow_signal

            orders = self.execute(product, m, fair_price, signal, pos, limit)

            if orders:
                result[product] = orders

            # Track delta
            delta = self.bs_delta(S, k, T, fair_iv)
            net_delta += pos * delta

        # 6. SIMPLE DELTA HEDGE (only when large)
        pos_u = state.position.get("VELVETFRUIT_EXTRACT", 0)
        hedge_needed = int(-net_delta - pos_u)

        if abs(hedge_needed) > 20:
            size = min(10, abs(hedge_needed))
            if hedge_needed > 0:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["ask"], size)]
            else:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["bid"], -size)]

        return result, conv, jsonpickle.encode(data)

    # Added missing bs_delta
    def bs_delta(self, S, K, T, sigma):
        if T <= 0:
            return 1 if S > K else 0
        d1 = (math.log(S / K) + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
        return 0.5 * (1 + math.erf(d1 / math.sqrt(2)))