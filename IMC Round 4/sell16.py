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
        self.mark01_trades = deque(maxlen=50)
        self.debug_log = []  # Store debug info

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

    def execute(self, product, m, fair, signal, pos, limit):
        orders = []
        signal = max(-2, min(2, signal))
        inv_skew = -0.03 * (pos / (limit + 1e-6))
        fair_adj = fair + signal * 0.5 + inv_skew

        buy_edge = fair_adj - m["ask"]
        sell_edge = m["bid"] - fair_adj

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

    def update_mark01(self, state):
        for trades in state.market_trades.values():
            for t in trades:
                if t.buyer == "Mark 01":
                    self.mark01_flow = 0.95 * self.mark01_flow + 0.05 * t.quantity
                    self.mark01_trades.append(t.quantity)
                elif t.seller == "Mark 01":
                    self.mark01_flow = 0.95 * self.mark01_flow + 0.05 * (-t.quantity)
                    self.mark01_trades.append(-t.quantity)

    def mark01_alpha(self) -> float:
        alpha = np.tanh(self.mark01_flow / 30.0)
        if len(self.mark01_trades) > 10:
            recent_avg = np.mean(list(self.mark01_trades)[-10:])
            if abs(recent_avg) > 50:
                alpha = alpha * 0.5
        return max(-1.0, min(1.0, alpha))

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

        # DIAGNOSTIC: Log arbitrage opportunities
        if best_bid > ex_ask:
            self.debug_log.append(f"ARB: local_bid={best_bid} > ex_ask={ex_ask}, diff={best_bid - ex_ask}")
        if best_ask < ex_bid:
            self.debug_log.append(f"ARB: local_ask={best_ask} < ex_bid={ex_bid}, diff={ex_bid - best_ask}")

        orders = []
        conversions = 0

        # SELL local when local bid > external ask (arbitrage)
        if best_bid > ex_ask + 1 and pos > -limit:
            size = min(self.CONVERSION_LIMIT, limit + pos)
            if size > 0:
                self.debug_log.append(f"HYDROGEL_SELL: size={size}, price={best_bid}, pos={pos}")
                orders.append(Order(product, best_bid, -size))
                conversions = size

        # BUY local when local ask < external bid (arbitrage)
        elif best_ask < ex_bid - 1 and pos < limit:
            size = min(self.CONVERSION_LIMIT, limit - pos)
            if size > 0:
                self.debug_log.append(f"HYDROGEL_BUY: size={size}, price={best_ask}, pos={pos}")
                orders.append(Order(product, best_ask, size))
                conversions = -size

        # NO PASSIVE ORDERS - only pure arbitrage
        return orders, conversions

    def run(self, state: TradingState):

        data = jsonpickle.decode(state.traderData) if state.traderData else {
            "hist": [],
            "traders": {}
        }

        # Load previous debug logs
        if "debug_log" in data:
            self.debug_log = data["debug_log"][-50:]  # Keep last 50

        result = {}

        # Track Mark 01
        self.update_mark01(state)
        flow_signal = self.mark01_alpha()

        # DIAGNOSTIC: Log Mark 01 flow
        if abs(self.mark01_flow) > 10:
            self.debug_log.append(f"Mark01 flow: {self.mark01_flow:.1f}, alpha: {flow_signal:.2f}")

        # Hydrogel (PURE ARBITRAGE - should be profitable)
        h_orders, conv = self.hydrogel(state)
        if h_orders:
            result["HYDROGEL_PACK"] = h_orders

        # Underlying
        od_u = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not od_u:
            # Save debug logs to traderData
            data["debug_log"] = self.debug_log[-100:]
            return result, conv, jsonpickle.encode(data)

        m_u = self.features(od_u)
        if not m_u:
            data["debug_log"] = self.debug_log[-100:]
            return result, conv, jsonpickle.encode(data)

        S = m_u["mid"]
        T = 4 / 252

        # DIAGNOSTIC: Log underlying price
        self.debug_log.append(f"S={S:.1f}, mark01_flow={self.mark01_flow:.1f}")

        # History
        data["hist"].append(S)
        if len(data["hist"]) > 50:
            data["hist"].pop(0)

        returns = np.diff(data["hist"])
        vol = np.std(returns) if len(returns) > 5 else 1

        # Mean reversion signal
        mr_signal = -(S - np.mean(data["hist"])) / (vol + 1e-6)
        mr_signal = max(-1, min(1, mr_signal))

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

            market_iv = self.iv(m["mid"], S, k, T)
            fair_iv = self.smile_iv(k, S, strikes, ivs)

            fair_price = self.bs_price(S, k, T, fair_iv)

            iv_diff = market_iv - fair_iv
            iv_signal = -np.tanh(iv_diff * 3) * 1.5

            # DIAGNOSTIC: Log large IV differences
            if abs(iv_diff) > 0.05:
                self.debug_log.append(f"{product}: market_iv={market_iv:.3f}, fair_iv={fair_iv:.3f}, diff={iv_diff:.3f}")

            # Combine signals
            signal = 0.6 * iv_signal + 0.2 * mr_signal + 0.2 * flow_signal
            signal = max(-1.5, min(1.5, signal))

            orders = self.execute(product, m, fair_price, signal, pos, limit)

            if orders:
                result[product] = orders

            delta = self.bs_delta(S, k, T, fair_iv)
            net_delta += pos * delta

        # Delta hedge
        pos_u = state.position.get("VELVETFRUIT_EXTRACT", 0)
        hedge_needed = int(-net_delta - pos_u)

        if abs(hedge_needed) > 15:
            size = min(abs(hedge_needed), 10)
            if hedge_needed > 0:
                self.debug_log.append(f"HEDGE_BUY: size={size}, delta_hedge needed={hedge_needed}")
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["ask"], size)]
            else:
                self.debug_log.append(f"HEDGE_SELL: size={size}, delta_hedge needed={hedge_needed}")
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["bid"], -size)]

        # Underlying mean reversion
        if abs(mr_signal) > 0.5 and abs(pos_u) < 150:
            size = min(5, 200 - abs(pos_u))
            if mr_signal > 0 and pos_u < 200:
                self.debug_log.append(f"MR_BUY: size={size}, mr_signal={mr_signal:.2f}")
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["ask"], size)]
            elif mr_signal < 0 and pos_u > -200:
                self.debug_log.append(f"MR_SELL: size={size}, mr_signal={mr_signal:.2f}")
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["bid"], -size)]

        # Save debug logs to persist across rounds
        data["debug_log"] = self.debug_log[-100:]
        
        # Print last 10 debug lines to console (visible in IMC Prosperity logs)
        print("\n=== LAST 10 DEBUG LOGS ===")
        for line in self.debug_log[-10:]:
            print(line)
        print("=========================\n")

        return result, conv, jsonpickle.encode(data)