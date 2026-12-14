from typing import Dict, List, Tuple, Optional
import math
import numpy as np
from scipy.stats import norm
from collections import defaultdict
from datamodel import TradingState, Order

# Position limits (from IMC platform)
POSITION_LIMITS = {
    'HYDROGEL_PACK': 200,
    'VELVETFRUIT_EXTRACT': 200,
}

# All option strikes
STRIKES = [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]

# Maximum sizing per strike
MAX_SIZING = {
    4000: 300, 4500: 300, 5000: 300, 5100: 300, 5200: 300,
    5300: 300, 5400: 300, 5500: 300, 6000: 300, 6500: 300,
}

for strike in STRIKES:
    POSITION_LIMITS[f'VEV_{strike}'] = MAX_SIZING[strike]

# Strategy parameters
MAX_DELTA_EXPOSURE = 500
MAX_VEGA_EXPOSURE = 20000
IMPLIED_VOL_THRESHOLD = 0.05
HISTORICAL_VOL_WINDOW = 8
DAYS_TO_EXPIRY = 5
ANNUALIZATION_FACTOR = 252
HEDGE_THRESHOLD = 35

# Volatility surface parameters
VOL_SURFACE_DECAY = 0.95
MIN_VOL_SURFACE_POINTS = 5


class BlackScholes:
    """Black-Scholes options pricing model with Greeks"""
    
    @staticmethod
    def d1(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        if T <= 0 or sigma <= 0:
            return float('inf') if S > K else float('-inf')
        return (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    
    @staticmethod
    def d2(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        return BlackScholes.d1(S, K, T, sigma, r) - sigma * math.sqrt(T)
    
    @staticmethod
    def call_price(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        if T <= 0:
            return max(0, S - K)
        d1 = BlackScholes.d1(S, K, T, sigma, r)
        d2 = BlackScholes.d2(S, K, T, sigma, r)
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    
    @staticmethod
    def delta_call(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        if T <= 0:
            return 1.0 if S > K else 0.0
        return norm.cdf(BlackScholes.d1(S, K, T, sigma, r))
    
    @staticmethod
    def gamma(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        if T <= 0:
            return 0.0
        d1 = BlackScholes.d1(S, K, T, sigma, r)
        return norm.pdf(d1) / (S * sigma * math.sqrt(T))
    
    @staticmethod
    def vega(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        if T <= 0:
            return 0.0
        d1 = BlackScholes.d1(S, K, T, sigma, r)
        return S * norm.pdf(d1) * math.sqrt(T) / 100
    
    @staticmethod
    def theta(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        if T <= 0:
            return 0.0
        d1 = BlackScholes.d1(S, K, T, sigma, r)
        d2 = BlackScholes.d2(S, K, T, sigma, r)
        theta_val = -(S * norm.pdf(d1) * sigma) / (2 * math.sqrt(T))
        theta_val -= r * K * np.exp(-r * T) * norm.cdf(d2)
        return theta_val / 365


class VolatilitySurface:
    """Dynamic volatility surface fitting across strikes"""
    
    def __init__(self):
        self.surface_coefficients = None
        self.smile_strength = 0.5
        
    def get_fair_iv(self, K: float, S: float, T: float, historical_vol: float) -> float:
        moneyness = K / S
        
        if self.surface_coefficients is not None:
            a, b, c = self.surface_coefficients
            fair_iv = a * moneyness**2 + b * moneyness + c
            fair_iv = max(0.08, min(1.20, fair_iv))
            return fair_iv
        
        smile_factor = 1.0 + self.smile_strength * (moneyness - 1.0) ** 2
        term_factor = 1.0 + 0.1 * (5 - T * 252) / 5
        return historical_vol * smile_factor * term_factor
    
    def update_surface(self, market_data: Dict, S: float, T: float, historical_vol: float) -> None:
        strikes = []
        ivs = []
        
        for product, data in market_data.items():
            if product.startswith('VEV_') and data.get('bid', 0) > 0:
                strike = int(product.split('_')[1])
                bid = data.get('bid', 0)
                
                try:
                    iv = self._calc_iv(bid, S, strike, T, historical_vol)
                    if 0.05 <= iv <= 1.50:
                        strikes.append(strike)
                        ivs.append(iv)
                except:
                    continue
        
        if len(strikes) >= MIN_VOL_SURFACE_POINTS:
            moneyness = [k / S for k in strikes]
            try:
                coefficients = np.polyfit(moneyness, ivs, 2)
                self.surface_coefficients = coefficients
            except:
                pass
    
    def _calc_iv(self, bid: float, S: float, K: float, T: float, historical_vol: float) -> float:
        if bid <= 0 or S <= 0 or K <= 0 or T <= 0:
            return historical_vol
        
        sigma = 0.35
        for _ in range(30):
            try:
                price = BlackScholes.call_price(S, K, T, sigma)
                vega = BlackScholes.vega(S, K, T, sigma)
                diff = price - bid
                if abs(diff) < 0.001:
                    break
                if vega > 0.0001:
                    sigma -= diff / vega
                sigma = max(0.08, min(1.20, sigma))
            except:
                break
        return sigma


class Trader:
    def __init__(self):
        self.positions = defaultdict(int)
        self.price_history = {f'VEV_{strike}': [] for strike in STRIKES}
        self.price_history['VELVETFRUIT_EXTRACT'] = []
        self.price_history['HYDROGEL_PACK'] = []
        self.implied_vols = {}
        self.historical_vol = 0.25
        self.vol_surface = VolatilitySurface()
        self.net_delta = 0.0
        self.net_vega = 0.0
        self.filled_positions = defaultdict(int)
        self.total_trades = 0
    
    def calculate_iv(self, price: float, S: float, K: float, T: float) -> float:
        if price <= 0 or S <= 0 or K <= 0 or T <= 0:
            return 0.25
        sigma = 0.35
        for _ in range(50):
            try:
                bs_price = BlackScholes.call_price(S, K, T, sigma)
                vega = BlackScholes.vega(S, K, T, sigma)
                diff = bs_price - price
                if abs(diff) < 0.001:
                    break
                if vega > 0.0001:
                    sigma -= diff / vega
                sigma = max(0.08, min(1.20, sigma))
            except:
                break
        return sigma
    
    def update_historical_vol(self) -> None:
        prices = self.price_history['VELVETFRUIT_EXTRACT']
        if len(prices) < HISTORICAL_VOL_WINDOW:
            return
        returns = []
        for i in range(1, len(prices)):
            if prices[i-1] > 0:
                returns.append(math.log(prices[i] / prices[i-1]))
        if len(returns) < 2:
            return
        current_vol = np.std(returns) * math.sqrt(ANNUALIZATION_FACTOR)
        self.historical_vol = 0.7 * self.historical_vol + 0.3 * current_vol
        self.historical_vol = max(0.12, min(0.60, self.historical_vol))
    
    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        """Main trading function - called by IMC platform"""
        result = {}
        
        for product in ['HYDROGEL_PACK', 'VELVETFRUIT_EXTRACT'] + [f'VEV_{s}' for s in STRIKES]:
            result[product] = []
        
        # Get market data from state
        market_data = {}
        for product, order_depth in state.order_depths.items():
            if order_depth.buy_orders and order_depth.sell_orders:
                best_bid = max(order_depth.buy_orders.keys())
                best_ask = min(order_depth.sell_orders.keys())
                market_data[product] = {
                    'bid': best_bid,
                    'ask': best_ask,
                    'mid': (best_bid + best_ask) / 2
                }
        
        # Get underlying price
        underlying = market_data.get('VELVETFRUIT_EXTRACT', {})
        S = underlying.get('mid', 0)
        if S == 0:
            return result
        
        T = DAYS_TO_EXPIRY / ANNUALIZATION_FACTOR
        
        # Update price history
        for product, data in market_data.items():
            if product in self.price_history:
                mid = data.get('mid', 0)
                if mid > 0:
                    self.price_history[product].append(mid)
                    if len(self.price_history[product]) > 100:
                        self.price_history[product] = self.price_history[product][-100:]
        
        # Update volatility
        self.update_historical_vol()
        
        # Update volatility surface
        self.vol_surface.update_surface(market_data, S, T, self.historical_vol)
        
        # Track orders per product
        product_orders = defaultdict(list)
        
        # 1. Sell overpriced options
        for product in self.price_history.keys():
            if not product.startswith('VEV_'):
                continue
            
            data = market_data.get(product, {})
            bid = data.get('bid', 0)
            if bid == 0:
                continue
            
            strike = int(product.split('_')[1])
            fair_iv = self.vol_surface.get_fair_iv(strike, S, T, self.historical_vol)
            fair_price = BlackScholes.call_price(S, strike, T, fair_iv)
            
            if fair_price <= 0:
                continue
            
            price_premium = (bid - fair_price) / fair_price
            
            if price_premium >= IMPLIED_VOL_THRESHOLD:
                current_pos = state.position.get(product, 0)
                max_pos = POSITION_LIMITS.get(product, 300)
                
                if current_pos > -max_pos:
                    remaining = max_pos + current_pos
                    size = min(30, remaining)
                    
                    if size > 0:
                        product_orders[product].append(Order(product, bid, -size))
                        self.total_trades += 1
        
        # 2. Delta hedging
        net_delta = 0
        for product, pos in state.position.items():
            if product.startswith('VEV_') and pos != 0:
                strike = int(product.split('_')[1])
                iv = self.calculate_iv(market_data.get(product, {}).get('bid', 0), S, strike, T)
                net_delta += pos * BlackScholes.delta_call(S, strike, T, iv)
        
        if abs(net_delta) > MAX_DELTA_EXPOSURE:
            hedge_needed = net_delta - MAX_DELTA_EXPOSURE if net_delta > 0 else net_delta + MAX_DELTA_EXPOSURE
            hedge_needed = int(hedge_needed * 0.5)
            hedge_needed = max(-30, min(30, hedge_needed))
            
            if abs(hedge_needed) > 5:
                underlying_data = market_data.get('VELVETFRUIT_EXTRACT', {})
                current_underlying = state.position.get('VELVETFRUIT_EXTRACT', 0)
                
                if hedge_needed > 0:
                    best_ask = underlying_data.get('ask', 0)
                    if best_ask > 0 and current_underlying < POSITION_LIMITS['VELVETFRUIT_EXTRACT']:
                        size = min(abs(hedge_needed), POSITION_LIMITS['VELVETFRUIT_EXTRACT'] - current_underlying, 30)
                        if size > 0:
                            product_orders['VELVETFRUIT_EXTRACT'].append(Order('VELVETFRUIT_EXTRACT', best_ask, size))
                else:
                    best_bid = underlying_data.get('bid', 0)
                    if best_bid > 0 and current_underlying > -POSITION_LIMITS['VELVETFRUIT_EXTRACT']:
                        size = min(abs(hedge_needed), POSITION_LIMITS['VELVETFRUIT_EXTRACT'] + current_underlying, 30)
                        if size > 0:
                            product_orders['VELVETFRUIT_EXTRACT'].append(Order('VELVETFRUIT_EXTRACT', best_bid, -size))
        
        # 3. HYDROGEL mean reversion
        hydrogel_data = market_data.get('HYDROGEL_PACK', {})
        h_bid = hydrogel_data.get('bid', 0)
        h_ask = hydrogel_data.get('ask', 0)
        
        if h_bid > 0 and h_ask > 0:
            h_mid = (h_bid + h_ask) / 2
            h_prices = self.price_history.get('HYDROGEL_PACK', [])
            
            if len(h_prices) >= 20:
                h_sma = sum(h_prices[-20:]) / 20
                h_std = np.std(h_prices[-20:])
                h_lower = h_sma - 2 * h_std
                h_upper = h_sma + 2 * h_std
                h_pos = state.position.get('HYDROGEL_PACK', 0)
                
                if h_mid <= h_lower and h_pos < POSITION_LIMITS['HYDROGEL_PACK']:
                    size = min(30, POSITION_LIMITS['HYDROGEL_PACK'] - h_pos)
                    if size > 0:
                        product_orders['HYDROGEL_PACK'].append(Order('HYDROGEL_PACK', h_ask, size))
                elif h_mid >= h_upper and h_pos > -POSITION_LIMITS['HYDROGEL_PACK']:
                    size = min(30, POSITION_LIMITS['HYDROGEL_PACK'] + h_pos)
                    if size > 0:
                        product_orders['HYDROGEL_PACK'].append(Order('HYDROGEL_PACK', h_bid, -size))
        
        # Convert to result format
        for product, orders in product_orders.items():
            result[product] = orders
        
        return result
