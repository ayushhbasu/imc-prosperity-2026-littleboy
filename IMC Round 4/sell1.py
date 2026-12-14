from datamodel import OrderDepth, TradingState, Order, Trade, Observation
from typing import Dict, List, Optional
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
    # ROUND 4 SPECIFIC: MACARONS (HYDROGEL_PACK) ARBITRAGE
    # =========================
    # External bid/ask (from observations.conversionObservations)
    # Taker bot fills orders at int(externalBid + 0.5) approximately 60% of the time
    TAKER_BOT_OFFSET = 0.5
    TAKER_BOT_FILL_PROBABILITY = 0.6
    CONVERSION_LIMIT = 10  # Can convert 10 units per timestep
    
    # =========================
    # SUNLIGHT/CRITICAL INDEX FEATURES (Machine Learning)
    # =========================
    SUNLIGHT_CRITICAL_THRESHOLD = 45
    SUNLIGHT_CRITICAL_TIME_THRESHOLD = 30
    
    # Logistic regression coefficients (from analysis)
    LR_COEFF = {
        'intercept': 0.0,
        'sunlight_diff': -2.0517,
        'sunlight_critical': 0.4737,
        'sunlight_critical_time': -0.0014,
        'sunlight_diff_critical': -0.0020,
        'sunlight_critical_time_2': 0.0001
    }
    
    # Trading thresholds
    BUY_THRESHOLD = 0.51
    SELL_THRESHOLD = 0.49

    # Cross-product signal parameters
    OPT_SIGNAL_THRESHOLD = 2
    SPOT_ADJUSTMENT_FACTOR = 0.5
    
    # Queue positioning parameters
    QUEUE_DEPTH_THRESHOLD = 20
    PRICE_STEP = 1
    
    # Counterparty tracking parameters
    COUNTERPARTY_HISTORY_WINDOW = 100
    SMART_MONEY_THRESHOLD = 0.6
    FOLLOW_STRENGTH = 0.5


class CounterpartyTracker:
    """
    Tracks and analyzes counterparty behavior to identify smart money
    For Round 4: Uses buyer/seller IDs from market trades
    """
    
    def __init__(self):
        self.trade_history = defaultdict(list)
        self.win_rates = {}
        self.smart_counterparties = set()
    
    def update(self, state: TradingState, current_prices: Dict[str, float]):
        """Process market trades to learn counterparty behavior"""
        
        for product, trades in state.market_trades.items():
            for trade in trades:
                if trade.buyer:
                    self._record_trade(trade.buyer, product, trade.price, 
                                       current_prices.get(product, trade.price), "BUY")
                if trade.seller:
                    self._record_trade(trade.seller, product, trade.price,
                                       current_prices.get(product, trade.price), "SELL")
        
        self._update_win_rates(current_prices)
    
    def _record_trade(self, counterparty: str, product: str, price: float, 
                      current_price: float, side: str):
        
        if side == "BUY":
            is_profitable = current_price > price
        else:
            is_profitable = current_price < price
        
        self.trade_history[counterparty].append({
            'timestamp': len(self.trade_history[counterparty]),
            'product': product,
            'price': price,
            'side': side,
            'profitable': is_profitable
        })
        
        if len(self.trade_history[counterparty]) > 100:
            self.trade_history[counterparty].pop(0)
    
    def _update_win_rates(self, current_prices: Dict[str, float]):
        for counterparty, trades in self.trade_history.items():
            if len(trades) < 10:
                continue
            
            wins = sum(1 for t in trades if t['profitable'])
            win_rate = wins / len(trades)
            self.win_rates[counterparty] = win_rate
            
            if win_rate >= 0.6:
                self.smart_counterparties.add(counterparty)
            elif counterparty in self.smart_counterparties:
                self.smart_counterparties.discard(counterparty)
    
    def get_smart_money_signal(self, product: str = None) -> float:
        if not self.smart_counterparties:
            return 0.0
        
        smart_buy_pressure = 0
        smart_sell_pressure = 0
        
        for counterparty in self.smart_counterparties:
            trades = self.trade_history.get(counterparty, [])
            if not trades:
                continue
            
            recent_trades = trades[-10:]
            buys = sum(1 for t in recent_trades if t['side'] == 'BUY')
            sells = sum(1 for t in recent_trades if t['side'] == 'SELL')
            
            smart_buy_pressure += buys
            smart_sell_pressure += sells
        
        total_smart_activity = smart_buy_pressure + smart_sell_pressure
        if total_smart_activity == 0:
            return 0.0
        
        net_pressure = (smart_buy_pressure - smart_sell_pressure) / total_smart_activity
        return net_pressure * 0.5
    
    def get_top_performers(self, n: int = 3) -> List[str]:
        sorted_counterparties = sorted(self.win_rates.items(), 
                                       key=lambda x: x[1], reverse=True)
        return [c[0] for c in sorted_counterparties[:n]]


class Trader:
    def __init__(self):
        self.counterparty_tracker = None
        self.sunlight_history = []  # Track sunlight over time
        self.critical_time_counter = 0
    
    # =========================
    # SUNLIGHT FEATURES (Round 4 Machine Learning)
    # =========================
    def extract_sunlight_features(self, observations: Observation) -> Dict[str, float]:
        """Extract features from sunlight observations for logistic regression"""
        
        sunlight = observations.plainValueObservations.get('sunlight', 0)
        
        # Update history
        self.sunlight_history.append(sunlight)
        if len(self.sunlight_history) > 10:
            self.sunlight_history.pop(0)
        
        features = {}
        
        # sunlight_diff: change in sunlight over last 5 timestamps
        if len(self.sunlight_history) >= 5:
            features['sunlight_diff'] = sunlight - self.sunlight_history[-5]
        else:
            features['sunlight_diff'] = 0
        
        # sunlight_critical: binary if sunlight is below threshold (45)
        features['sunlight_critical'] = 1 if sunlight < self.SUNLIGHT_CRITICAL_THRESHOLD else 0
        
        # Update critical time counter
        if features['sunlight_critical']:
            self.critical_time_counter += 1
        else:
            self.critical_time_counter = max(0, self.critical_time_counter - 1)
        
        # sunlight_critical_time: binary if critical for > 30 timestamps
        features['sunlight_critical_time'] = 1 if self.critical_time_counter > self.SUNLIGHT_CRITICAL_TIME_THRESHOLD else 0
        
        # sunlight_diff_critical: change in sunlight when critical
        if features['sunlight_critical'] and len(self.sunlight_history) >= 2:
            features['sunlight_diff_critical'] = sunlight - self.sunlight_history[-2]
        else:
            features['sunlight_diff_critical'] = 0
        
        # sunlight_critical_time_2: (critical_time)^1.3
        features['sunlight_critical_time_2'] = (self.critical_time_counter ** 1.3) / 1000
        
        return features
    
    def predict_movement(self, observations: Observation) -> float:
        """Logistic regression prediction for price movement"""
        
        features = self.extract_sunlight_features(observations)
        
        # Linear combination
        logit = (
            self.LR_COEFF['intercept'] +
            self.LR_COEFF['sunlight_diff'] * features.get('sunlight_diff', 0) +
            self.LR_COEFF['sunlight_critical'] * features.get('sunlight_critical', 0) +
            self.LR_COEFF['sunlight_critical_time'] * features.get('sunlight_critical_time', 0) +
            self.LR_COEFF['sunlight_diff_critical'] * features.get('sunlight_diff_critical', 0) +
            self.LR_COEFF['sunlight_critical_time_2'] * features.get('sunlight_critical_time_2', 0)
        )
        
        # Sigmoid
        probability = 1 / (1 + math.exp(-logit))
        
        return probability
    
    # =========================
    # HYDROGEL ARBITRAGE WITH TAKER BOT (Round 4 Core Strategy)
    # =========================
    def hydrogel_arbitrage(self, state: TradingState, observations: Observation) -> List[Order]:
        """
        Exploit hidden taker bot that fills orders at int(externalBid + 0.5)
        This is the key Round 4 profit source (80k-160k expected)
        """
        orders = []
        
        # Get Hydrogel order depth
        od_h = state.order_depths.get("HYDROGEL_PACK")
        if not od_h or not od_h.buy_orders or not od_h.sell_orders:
            return orders
        
        # Get external prices from conversion observations
        conv_obs = observations.conversionObservations.get("HYDROGEL_PACK")
        if not conv_obs:
            return orders
        
        external_bid = conv_obs.bidPrice
        external_ask = conv_obs.askPrice
        transport_fees = conv_obs.transportFees
        import_tariff = conv_obs.importTariff
        export_tariff = conv_obs.exportTariff
        
        # Calculate effective external prices after fees
        effective_external_ask = external_ask + transport_fees + import_tariff
        effective_external_bid = external_bid - transport_fees - export_tariff
        
        # Local best prices
        local_best_bid = max(od_h.buy_orders.keys())
        local_best_ask = min(od_h.sell_orders.keys())
        
        current_position = state.position.get("HYDROGEL_PACK", 0)
        max_position = self.POSITION_LIMITS["HYDROGEL_PACK"]
        
        # ================================================================
        # KEY STRATEGY: Place orders at price that triggers taker bot
        # The taker bot fills orders at int(externalBid + 0.5) about 60% of the time
        # ================================================================
        
        taker_bot_price = int(external_bid + self.TAKER_BOT_OFFSET)
        
        # Only quote up to conversion limit per timestep
        quote_volume = min(self.CONVERSION_LIMIT, max_position - abs(current_position))
        
        # Sell locally to taker bot (capture arbitrage)
        if taker_bot_price > local_best_bid and current_position > -max_position:
            # Expected value calculation with fill probability
            expected_value = taker_bot_price * self.TAKER_BOT_FILL_PROBABILITY + \
                           local_best_bid * (1 - self.TAKER_BOT_FILL_PROBABILITY)
            
            if expected_value > effective_external_ask + 1:
                orders.append(Order("HYDROGEL_PACK", taker_bot_price, -quote_volume))
        
        # Standard arbitrage: local bid > external ask (after fees)
        if local_best_bid > effective_external_ask + 1 and current_position > -max_position:
            # Can convert out (sell locally, buy externally)
            volume = min(self.CONVERSION_LIMIT, max_position + current_position)
            if volume > 0:
                orders.append(Order("HYDROGEL_PACK", local_best_bid, -volume))
        
        # Standard arbitrage: local ask < external bid (after fees)
        if local_best_ask < effective_external_bid - 1 and current_position < max_position:
            # Can convert in (buy locally, sell externally)
            volume = min(self.CONVERSION_LIMIT, max_position - current_position)
            if volume > 0:
                orders.append(Order("HYDROGEL_PACK", local_best_ask, volume))
        
        # Also provide liquidity at taker bot price
        if len(orders) == 0:
            # Place passive orders at taker bot price when no arbitrage
            if current_position < max_position:
                orders.append(Order("HYDROGEL_PACK", taker_bot_price, quote_volume))
            if current_position > -max_position:
                orders.append(Order("HYDROGEL_PACK", taker_bot_price, -quote_volume))
        
        return orders
    
    # =========================
    # MACARON TRADING WITH ML SIGNAL (Logistic Regression)
    # =========================
    def hydrogel_ml_trading(self, state: TradingState, observations: Observation) -> List[Order]:
        """
        Use logistic regression prediction from sunlight features to trade Macarons
        This is the ML approach from the document
        """
        orders = []
        
        od_h = state.order_depths.get("HYDROGEL_PACK")
        if not od_h or not od_h.buy_orders or not od_h.sell_orders:
            return orders
        
        # Get prediction from logistic regression
        prediction = self.predict_movement(observations)
        
        local_best_bid = max(od_h.buy_orders.keys())
        local_best_ask = min(od_h.sell_orders.keys())
        current_position = state.position.get("HYDROGEL_PACK", 0)
        max_position = self.POSITION_LIMITS["HYDROGEL_PACK"]
        
        volume = min(self.CONVERSION_LIMIT, max_position - abs(current_position))
        
        # Trade based on prediction thresholds
        if prediction > self.BUY_THRESHOLD and current_position < max_position:
            # Buy signal
            orders.append(Order("HYDROGEL_PACK", local_best_ask, volume))
        
        elif prediction < self.SELL_THRESHOLD and current_position > -max_position:
            # Sell signal
            orders.append(Order("HYDROGEL_PACK", local_best_bid, -volume))
        
        return orders
    
    # =========================
    # BLACK-SCHOLES (unchanged)
    # =========================
    def bs_price(self, S, K, T, sigma):
        if T <= 0:
            return max(0, S - K)
        d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
        return S * N(d1) - K * N(d2)

    def bs_vega(self, S, K, T, sigma):
        if T <= 0 or sigma <= 0:
            return 0.01
        d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
        return S * math.sqrt(T) * (1 / math.sqrt(2 * math.pi)) * math.exp(-d1**2 / 2)

    def gamma(self, S, K, T, sigma):
        if T <= 0 or sigma <= 0:
            return 0.0
        d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
        return math.exp(-d1**2 / 2) / (S * sigma * math.sqrt(2 * math.pi * T))

    def iv(self, price, S, K, T):
        if price <= 0 or S <= 0:
            return 0.30
        sigma = 0.30
        for _ in range(25):
            price_est = self.bs_price(S, K, T, sigma)
            vega = self.bs_vega(S, K, T, sigma)
            if vega < 1e-6:
                break
            diff = price_est - price
            if abs(diff) < 1e-3:
                break
            sigma -= diff / vega
            sigma = max(0.05, min(1.5, sigma))
        return sigma

    def delta(self, S, K, T, sigma):
        if T <= 0:
            return 1.0 if S > K else 0.0
        d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
        return 0.5 * (1 + math.erf(d1 / math.sqrt(2)))

    # =========================
    # FEATURES
    # =========================
    def features(self, od: OrderDepth):
        best_bid = max(od.buy_orders.keys())
        best_ask = min(od.sell_orders.keys())

        bid_vol = od.buy_orders[best_bid]
        ask_vol = abs(od.sell_orders[best_ask])

        mid = (best_bid + best_ask) / 2
        spread = best_ask - best_bid

        total = bid_vol + ask_vol
        imbalance = (bid_vol - ask_vol) / total if total > 0 else 0

        micro = (best_bid * ask_vol + best_ask * bid_vol) / (total + 1e-6)

        return {
            "bid": best_bid,
            "ask": best_ask,
            "mid": mid,
            "spread": spread,
            "imbalance": imbalance,
            "bid_vol": bid_vol,
            "ask_vol": ask_vol,
            "micro": micro
        }

    # =========================
    # QUEUE POSITIONING
    # =========================
    def get_queue_position(self, od: OrderDepth, price: int, is_buy: bool) -> int:
        if is_buy:
            return sum(v for p, v in od.buy_orders.items() if p > price)
        else:
            return sum(v for p, v in od.sell_orders.items() if p < price)

    def get_optimal_price_with_queue(self, od: OrderDepth, base_price: int, is_buy: bool, volume: int) -> int:
        if is_buy:
            price = base_price
            queue_size = self.get_queue_position(od, price, True)
            while queue_size > self.QUEUE_DEPTH_THRESHOLD and price < min(od.sell_orders.keys()):
                price += self.PRICE_STEP
                queue_size = self.get_queue_position(od, price, True)
            return min(price, min(od.sell_orders.keys()) - 1)
        else:
            price = base_price
            queue_size = self.get_queue_position(od, price, False)
            while queue_size > self.QUEUE_DEPTH_THRESHOLD and price > max(od.buy_orders.keys()):
                price -= self.PRICE_STEP
                queue_size = self.get_queue_position(od, price, False)
            return max(price, max(od.buy_orders.keys()) + 1)

    # =========================
    # NORMALIZATION
    # =========================
    def normalize(self, x, scale):
        return x / (scale + 1e-6)

    # =========================
    # ENHANCED EXECUTION ENGINE
    # =========================
    def execute(self, product, m, fair, signal, pos, limit, od):
        orders = []
        fair_adj = fair + 0.5 * signal + 0.3 * (m["micro"] - m["mid"])
        spread = m["spread"]
        threshold = spread * 0.8 + 0.5
        buy_edge = fair_adj - m["ask"]
        sell_edge = m["bid"] - fair_adj
        confidence = abs(signal)
        size = int(5 + 20 * np.tanh(confidence))
        size = min(size, m["bid_vol"], m["ask_vol"])
        inv_penalty = abs(pos) / limit if limit > 0 else 0
        size = int(max(5, size * (1 - inv_penalty)))
        size = max(1, min(size, 30))

        if buy_edge > threshold:
            qty = min(size, limit - pos, m["ask_vol"])
            if qty > 0:
                orders.append(Order(product, m["ask"], qty))
        elif sell_edge > threshold:
            qty = min(size, limit + pos, m["bid_vol"])
            if qty > 0:
                orders.append(Order(product, m["bid"], -qty))
        else:
            buy_px = int(fair_adj - spread / 2)
            sell_px = int(fair_adj + spread / 2)
            if buy_px >= sell_px:
                buy_px = buy_px - 1
                sell_px = sell_px + 1
            if buy_px < m["ask"] and pos < limit:
                opt_buy_px = self.get_optimal_price_with_queue(od, buy_px, True, size)
                qty = min(size, limit - pos, m["bid_vol"])
                if qty > 0 and opt_buy_px < m["ask"]:
                    orders.append(Order(product, opt_buy_px, qty))
            if sell_px > m["bid"] and pos > -limit:
                opt_sell_px = self.get_optimal_price_with_queue(od, sell_px, False, size)
                qty = min(size, limit + pos, m["ask_vol"])
                if qty > 0 and opt_sell_px > m["bid"]:
                    orders.append(Order(product, opt_sell_px, -qty))
        return orders, buy_edge, sell_edge

    # =========================
    # GAMMA SCALPING
    # =========================
    def gamma_scalping(self, state, S, T, result):
        for k in self.STRIKES:
            product = f"VEV_{k}"
            od = state.order_depths.get(product)
            if not od or not od.buy_orders or not od.sell_orders:
                continue
            m = self.features(od)
            if min(m["bid_vol"], m["ask_vol"]) < 5:
                continue
            market_iv = self.iv(m["mid"], S, k, T)
            gamma_val = self.gamma(S, k, T, market_iv)
            if gamma_val > 0.0005:
                pos = state.position.get(product, 0)
                limit = self.POSITION_LIMITS[product]
                fair_iv = 0.3 * (1 + 0.5 * ((k / S) - 1) ** 2)
                fair_price = self.bs_price(S, k, T, fair_iv)
                price_premium = (m["mid"] - fair_price) / (fair_price + 1e-6)
                if price_premium < 0.15:
                    size = min(10, limit - pos, m["ask_vol"])
                    if size > 0 and pos < limit:
                        result[product] = [Order(product, m["ask"], size)]
        return result

    # =========================
    # BUTTERFLY ARBITRAGE
    # =========================
    def butterfly_arbitrage(self, state, result):
        prices = {}
        for k in self.STRIKES:
            product = f"VEV_{k}"
            od = state.order_depths.get(product)
            if od and od.buy_orders and od.sell_orders:
                prices[k] = (max(od.buy_orders.keys()) + min(od.sell_orders.keys())) / 2
        for i in range(len(self.STRIKES) - 2):
            k1, k2, k3 = self.STRIKES[i:i+3]
            if k1 in prices and k2 in prices and k3 in prices:
                butterfly = prices[k1] - 2 * prices[k2] + prices[k3]
                if butterfly < -1:
                    p1, p2, p3 = f"VEV_{k1}", f"VEV_{k2}", f"VEV_{k3}"
                    pos1 = state.position.get(p1, 0)
                    pos2 = state.position.get(p2, 0)
                    pos3 = state.position.get(p3, 0)
                    lim1 = self.POSITION_LIMITS[p1]
                    lim2 = self.POSITION_LIMITS[p2]
                    lim3 = self.POSITION_LIMITS[p3]
                    if (pos1 > -lim1 + 15 and pos2 < lim2 - 30 and pos3 > -lim3 + 15):
                        od1 = state.order_depths.get(p1)
                        od2 = state.order_depths.get(p2)
                        od3 = state.order_depths.get(p3)
                        if od1 and od2 and od3:
                            result[p1] = [Order(p1, max(od1.buy_orders.keys()), -15)]
                            result[p2] = [Order(p2, min(od2.sell_orders.keys()), 30)]
                            result[p3] = [Order(p3, max(od3.buy_orders.keys()), -15)]
        return result

    # =========================
    # MAIN
    # =========================
    def run(self, state: TradingState):
        
        # Initialize counterparty tracker
        if self.counterparty_tracker is None:
            self.counterparty_tracker = CounterpartyTracker()

        if state.traderData:
            data = jsonpickle.decode(state.traderData)
        else:
            data = {
                "w": {"iv": 8.0, "mom": 0.2, "flow": 0.3, "adv": 0.8},
                "history": {},
                "pnl_score": 0,
                "performance": [],
                "opt_buy_history": [],
                "opt_sell_history": []
            }

        w = data["w"]
        result = {}

        # =========================
        # UNDERLYING
        # =========================
        od_u = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not od_u or not od_u.buy_orders or not od_u.sell_orders:
            return result, 0, jsonpickle.encode(data)

        m_u = self.features(od_u)
        S = m_u["mid"]
        T = 4 / 252  # Round 4: 4 days to expiry

        # Build current prices dict for counterparty tracking
        current_prices = {"VELVETFRUIT_EXTRACT": S}
        for k in self.STRIKES:
            product = f"VEV_{k}"
            od = state.order_depths.get(product)
            if od and od.buy_orders and od.sell_orders:
                current_prices[product] = (max(od.buy_orders.keys()) + min(od.sell_orders.keys())) / 2

        # =========================
        # COUNTERPARTY TRACKING
        # =========================
        self.counterparty_tracker.update(state, current_prices)
        smart_money_signal = self.counterparty_tracker.get_smart_money_signal()
        top_performers = self.counterparty_tracker.get_top_performers(3)
        if top_performers:
            data["top_counterparties"] = top_performers

        net_delta = 0
        opt_buy_signals = 0
        opt_sell_signals = 0

        # =========================
        # OPTIONS LOOP (IV SCALPING)
        # =========================
        for k in self.STRIKES:
            product = f"VEV_{k}"
            od = state.order_depths.get(product)
            if not od or not od.buy_orders or not od.sell_orders:
                continue
            m = self.features(od)
            pos = state.position.get(product, 0)
            limit = self.POSITION_LIMITS[product]
            hist = data["history"].setdefault(product, [])
            hist.append(m["mid"])
            if len(hist) > 50:
                hist.pop(0)

            fair_iv = 0.3 * (1 + 0.5 * ((k / S) - 1) ** 2)
            base_price = self.bs_price(S, k, T, fair_iv)
            market_iv = self.iv(m["mid"], S, k, T)
            iv_edge = market_iv - fair_iv
            momentum = hist[-1] - hist[-3] if len(hist) > 3 else 0
            flow = m["imbalance"] * m["spread"]
            adv = -m["imbalance"] if abs(m["imbalance"]) > 0.7 else 0

            iv_n = self.normalize(iv_edge, 0.05)
            mom_n = self.normalize(momentum, m["spread"])
            flow_n = self.normalize(flow, m["spread"])
            adv_n = adv

            signal = (w["iv"] * iv_n + w["mom"] * mom_n + w["flow"] * flow_n + 
                     w["adv"] * adv_n + 0.3 * smart_money_signal)

            orders, buy_edge, sell_edge = self.execute(product, m, base_price, signal, pos, limit, od)

            if orders:
                result[product] = orders
                if buy_edge > sell_edge:
                    opt_buy_signals += 1
                else:
                    opt_sell_signals += 1

            max_edge = max(buy_edge, sell_edge)
            if max_edge > 0:
                trade_quality = 1 if max_edge > m["spread"] else -0.5
                data["pnl_score"] += trade_quality
                data["performance"].append(1 if trade_quality > 0 else 0)
                if len(data["performance"]) > 200:
                    data["performance"].pop(0)

            win_rate = sum(data["performance"][-100:]) / 100 if len(data["performance"]) >= 100 else 0.5
            lr = 0.001 * (1 + np.tanh(data["pnl_score"] / 50)) * (0.5 + win_rate)

            w["iv"] += lr * iv_n * (trade_quality if max_edge > 0 else 0)
            w["mom"] += lr * mom_n * (trade_quality if max_edge > 0 else 0)
            w["flow"] += lr * flow_n * (trade_quality if max_edge > 0 else 0)
            w["adv"] += lr * adv_n * (trade_quality if max_edge > 0 else 0)

            w["iv"] = max(0, min(50, w["iv"]))
            w["mom"] = max(-5, min(5, w["mom"]))
            w["flow"] = max(-5, min(5, w["flow"]))
            w["adv"] = max(-5, min(5, w["adv"]))

            net_delta += pos * self.delta(S, k, T, market_iv)

        # =========================
        # CROSS-PRODUCT SIGNAL
        # =========================
        data["opt_buy_history"].append(opt_buy_signals)
        data["opt_sell_history"].append(opt_sell_signals)
        if len(data["opt_buy_history"]) > 10:
            data["opt_buy_history"].pop(0)
            data["opt_sell_history"].pop(0)
        
        avg_buy_signals = sum(data["opt_buy_history"]) / len(data["opt_buy_history"]) if data["opt_buy_history"] else 0
        avg_sell_signals = sum(data["opt_sell_history"]) / len(data["opt_sell_history"]) if data["opt_sell_history"] else 0
        
        spot_buy_adjustment = 0.0
        spot_sell_adjustment = 0.0
        
        if avg_buy_signals >= self.OPT_SIGNAL_THRESHOLD:
            spot_buy_adjustment = -self.SPOT_ADJUSTMENT_FACTOR
        if avg_sell_signals >= self.OPT_SIGNAL_THRESHOLD:
            spot_sell_adjustment = -self.SPOT_ADJUSTMENT_FACTOR

        # =========================
        # SPOT TRADING
        # =========================
        if od_u and od_u.buy_orders and od_u.sell_orders:
            pos = state.position.get("VELVETFRUIT_EXTRACT", 0)
            limit = self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"]
            hist = data["history"].setdefault("VELVETFRUIT_EXTRACT", [])
            hist.append(S)
            if len(hist) > 50:
                hist.pop(0)
            if len(hist) > 10:
                ema = sum(hist[-10:]) / 10
                adjusted_buy_thr = 2.0 + spot_buy_adjustment - smart_money_signal
                adjusted_sell_thr = 2.0 + spot_sell_adjustment + smart_money_signal
                spot_orders = []
                
                if m_u["ask"] <= ema - adjusted_buy_thr:
                    opt_price = self.get_optimal_price_with_queue(od_u, m_u["ask"], True, 15)
                    qty = min(15, limit - pos, m_u["ask_vol"])
                    if qty > 0:
                        spot_orders.append(Order("VELVETFRUIT_EXTRACT", opt_price, qty))
                
                if m_u["bid"] >= ema + adjusted_sell_thr:
                    opt_price = self.get_optimal_price_with_queue(od_u, m_u["bid"], False, 15)
                    qty = min(15, limit + pos, m_u["bid_vol"])
                    if qty > 0:
                        spot_orders.append(Order("VELVETFRUIT_EXTRACT", opt_price, -qty))
                
                buy_px = int(ema - 1)
                sell_px = int(ema + 1)
                
                if buy_px < m_u["ask"] and pos < limit:
                    opt_buy_px = self.get_optimal_price_with_queue(od_u, buy_px, True, 10)
                    qty = min(10, limit - pos, m_u["bid_vol"])
                    if qty > 0 and opt_buy_px < m_u["ask"]:
                        spot_orders.append(Order("VELVETFRUIT_EXTRACT", opt_buy_px, qty))
                
                if sell_px > m_u["bid"] and pos > -limit:
                    opt_sell_px = self.get_optimal_price_with_queue(od_u, sell_px, False, 10)
                    qty = min(10, limit + pos, m_u["ask_vol"])
                    if qty > 0 and opt_sell_px > m_u["bid"]:
                        spot_orders.append(Order("VELVETFRUIT_EXTRACT", opt_sell_px, -qty))
                
               