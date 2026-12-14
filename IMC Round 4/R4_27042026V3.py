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

    # =========================
    # BLACK SCHOLES (unchanged)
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
    # PULSE SHAPING (NEW - Physics Strategy #11)
    # =========================
    def __init__(self):
        # Pulse templates for each counterparty (trade size patterns)
        self.pulse_templates = {}  # counterparty -> list of recent sizes
        self.pulse_correlations = {}  # counterparty -> current correlation
        self.pulse_history = {}  # counterparty -> deque of sizes
        self.regime_states = deque(maxlen=100)  # For Fokker-Planck
        self.regime_volatility = 1.0
        
    def update_pulse(self, counterparty: str, trade_size: int):
        """Update pulse template for a counterparty (online learning)"""
        if counterparty not in self.pulse_history:
            self.pulse_history[counterparty] = deque(maxlen=50)
        self.pulse_history[counterparty].append(trade_size)
        
        # Build template after 20 trades
        if len(self.pulse_history[counterparty]) == 20:
            sizes = list(self.pulse_history[counterparty])
            mean = np.mean(sizes)
            std = np.std(sizes)
            if std > 0:
                self.pulse_templates[counterparty] = (np.array(sizes) - mean) / std
            else:
                self.pulse_templates[counterparty] = np.array(sizes) - mean
                
    def pulse_correlation(self, counterparty: str) -> float:
        """Current correlation to known pulse pattern (matched filter output)"""
        if counterparty not in self.pulse_templates:
            return 0.0
        if counterparty not in self.pulse_history:
            return 0.0
            
        template = self.pulse_templates[counterparty]
        recent = list(self.pulse_history[counterparty])
        
        if len(recent) < len(template):
            return 0.0
            
        # Last N trades matching template length
        recent_arr = np.array(recent[-len(template):])
        r_mean = np.mean(recent_arr)
        r_std = np.std(recent_arr)
        
        if r_std > 0:
            recent_norm = (recent_arr - r_mean) / r_std
        else:
            recent_norm = recent_arr - r_mean
            
        corr = np.corrcoef(template, recent_norm)[0, 1]
        return corr if not np.isnan(corr) else 0.0
    
    def fokker_planck_regime(self, imbalance: float) -> float:
        """
        Spectral gap detection from Fokker-Planck operator.
        Returns spread multiplier (1.0 normal, >1.5 unstable)
        """
        self.regime_states.append(imbalance)
        
        if len(self.regime_states) < 30:
            return 1.0
            
        # Compute local variance (proxy for spectral gap)
        recent = list(self.regime_states)[-30:]
        variance = np.var(recent)
        
        # High variance = regime unstable = wider spreads
        if variance > 0.15:
            return 1.8
        elif variance > 0.08:
            return 1.3
        else:
            return 1.0

    # =========================
    # FEATURES (unchanged)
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
    # EXECUTION ENGINE (UPDATED with regime multiplier)
    # =========================
    def execute(self, product, m, fair, signal, pos, limit, regime_mult=1.0):

        orders = []

        signal = max(-2, min(2, signal))

        inv_skew = -0.03 * (pos / (limit + 1e-6))

        fair_adj = fair + signal * 0.5 + inv_skew

        buy_edge = fair_adj - m["ask"]
        sell_edge = m["bid"] - fair_adj

        # Widen spreads in unstable regimes
        edge_threshold = 2.0 * regime_mult
        base_size = max(2, min(8, int(5 + 3 * abs(signal))))

        # Aggressive only with stronger edge in unstable regimes
        if buy_edge > edge_threshold and pos < limit:
            size = min(base_size, limit - pos, m["ask_vol"])
            if size > 0:
                orders.append(Order(product, m["ask"], size))

        if sell_edge > edge_threshold and pos > -limit:
            size = min(base_size, limit + pos, m["bid_vol"])
            if size > 0:
                orders.append(Order(product, m["bid"], -size))

        # Passive (smaller, safer)
        if abs(m["imbalance"]) < 0.5:
            buy_px = m["bid"] + 1
            sell_px = m["ask"] - 1

            if buy_px < m["ask"] and pos < limit:
                size = min(3, limit - pos, m["bid_vol"])
                if size > 0:
                    orders.append(Order(product, buy_px, size))

            if sell_px > m["bid"] and pos > -limit:
                size = min(3, limit + pos, m["ask_vol"])
                if size > 0:
                    orders.append(Order(product, sell_px, -size))

        return orders

    # =========================
    # SMILE (unchanged)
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
    # FLOW (UPDATED with pulse shaping)
    # =========================
    def update_traders(self, state, data):
        for trades in state.market_trades.values():
            for t in trades:
                trader = t.buyer or t.seller
                if trader is None:
                    continue
                stats = data["traders"].setdefault(trader, {"flow": 0.0, "sizes": []})
                signed = t.quantity if t.buyer == trader else -t.quantity
                stats["flow"] = 0.95 * stats["flow"] + 0.05 * signed
                
                # NEW: Update pulse shaping with trade size
                self.update_pulse(trader, t.quantity)
                
                # Store size for history
                if len(stats["sizes"]) > 50:
                    stats["sizes"] = stats["sizes"][-50:]
                stats["sizes"].append(t.quantity)

    def flow_alpha(self, data) -> float:
        """
        Enhanced flow alpha with pulse shaping matched filter.
        Differentiates between noise and pattern.
        """
        flows = [t["flow"] for t in data["traders"].values()]
        if not flows:
            return 0
            
        # Original: follow Mark 01
        mark_01_flow = data["traders"].get("Mark 01", {}).get("flow", 0)
        mark_signal = np.tanh(mark_01_flow / 50)
        
        # NEW: Pulse shaping signal - fade traders whose pattern correlates
        pulse_signals = []
        for trader, stats in data["traders"].items():
            corr = self.pulse_correlation(trader)
            if corr > 0.6:  # Pattern detected
                # Fade: if they've been buying, we sell
                flow_dir = np.sign(stats["flow"])
                pulse_signals.append(-flow_dir * corr)
        
        pulse_signal = np.mean(pulse_signals) if pulse_signals else 0
        pulse_signal = max(-0.5, min(0.5, pulse_signal))
        
        # Combine: 70% original, 30% pulse
        return 0.7 * mark_signal + 0.3 * pulse_signal

    # =========================
    # HYDROGEL (unchanged from your working version)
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

    # =========================
    # MAIN RUN (UPDATED with regime detection)
    # =========================
    def run(self, state: TradingState):

        data = jsonpickle.decode(state.traderData) if state.traderData else {
            "hist": [],
            "traders": {}
        }

        result = {}

        # Hydrogel (unchanged)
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

        # History
        data["hist"].append(S)
        if len(data["hist"]) > 50:
            data["hist"].pop(0)

        returns = np.diff(data["hist"])
        vol = np.std(returns) if len(returns) > 5 else 1

        # Mean reversion signal
        mr_signal = -(S - np.mean(data["hist"])) / (vol + 1e-6)
        mr_signal = max(-1, min(1, mr_signal))

        # NEW: Fokker-Planck regime detection from order imbalance
        regime_mult = self.fokker_planck_regime(m_u["imbalance"])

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

        # Flow signal (now includes pulse shaping)
        self.update_traders(state, data)
        flow_signal = self.flow_alpha(data)

        net_delta = 0

        # Options loop (pass regime_mult to execute)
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

            # Combine signals
            signal = 0.6 * iv_signal + 0.2 * mr_signal + 0.2 * flow_signal
            signal = max(-1.5, min(1.5, signal))

            # Pass regime_mult to execution
            orders = self.execute(product, m, fair_price, signal, pos, limit, regime_mult)

            if orders:
                result[product] = orders

            delta = self.bs_delta(S, k, T, fair_iv)
            net_delta += pos * delta

        # Delta hedge (unchanged)
        pos_u = state.position.get("VELVETFRUIT_EXTRACT", 0)
        hedge_needed = int(-net_delta - pos_u)

        if abs(hedge_needed) > 15:
            size = min(abs(hedge_needed), 10)
            if hedge_needed > 0:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["ask"], size)]
            else:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["bid"], -size)]

        # Mean reversion on underlying
        if abs(mr_signal) > 0.5 and abs(pos_u) < 150:
            size = min(5, 200 - abs(pos_u))
            if mr_signal > 0 and pos_u < 200:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["ask"], size)]
            elif mr_signal < 0 and pos_u > -200:
                result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", m_u["bid"], -size)]

        return result, conv, jsonpickle.encode(data)