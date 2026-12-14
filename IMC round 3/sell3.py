from typing import Dict, List, Tuple
import math
import numpy as np
from scipy.stats import norm
from collections import defaultdict

# Position limits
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
        """Black-Scholes call option price"""
        if T <= 0:
            return max(0, S - K)
        d1 = BlackScholes.d1(S, K, T, sigma, r)
        d2 = BlackScholes.d2(S, K, T, sigma, r)
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    
    @staticmethod
    def delta_call(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        """Call option delta"""
        if T <= 0:
            return 1.0 if S > K else 0.0
        return norm.cdf(BlackScholes.d1(S, K, T, sigma, r))
    
    @staticmethod
    def gamma(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        """Option gamma"""
        if T <= 0:
            return 0.0
        d1 = BlackScholes.d1(S, K, T, sigma, r)
        return norm.pdf(d1) / (S * sigma * math.sqrt(T))
    
    @staticmethod
    def vega(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
        """Option vega (per 1% IV change)"""
        if T <= 0:
            return 0.0
        d1 = BlackScholes.d1(S, K, T, sigma, r)
        return S * norm.pdf(d1) * math.sqrt(T) / 100


class Trader:
    def __init__(self):
        # Position tracking
        self.positions = defaultdict(int)
        
        # Price history for each product
        self.price_history = {f'VEV_{strike}': [] for strike in STRIKES}
        self.price_history['VELVETFRUIT_EXTRACT'] = []
        self.price_history['HYDROGEL_PACK'] = []
        
        # Volatility tracking
        self.implied_vols = {}
        self.historical_vol = 0.25
        
        # Greeks tracking
        self.net_delta = 0.0
        self.net_vega = 0.0
        
        # Performance tracking
        self.total_trades = 0
        self.cash = 1_000_000
        self.filled_positions = defaultdict(int)
    
    def calculate_implied_volatility(self, market_price: float, S: float, 
                                      K: float, T: float) -> float:
        """Calculate implied volatility using Newton-Raphson method"""
        if market_price <= 0 or S <= 0 or K <= 0 or T <= 0:
            return 0.25
        sigma = 0.35
        for _ in range(50):
            try:
                price = BlackScholes.call_price(S, K, T, sigma)
                vega = BlackScholes.vega(S, K, T, sigma)
                diff = price - market_price
                if abs(diff) < 0.001:
                    break
                if vega > 0.0001:
                    sigma -= diff / vega
                sigma = max(0.08, min(1.20, sigma))
            except:
                break
        return sigma
    
    def get_vol_with_smile(self, K: float, S: float, T: float) -> float:
        """Calculate strike-dependent volatility (volatility smile)"""
        moneyness = K / S
        smile_factor = 1.0 + 0.5 * (moneyness - 1.0) ** 2
        term_factor = 1.0 + 0.1 * (5 - T * 252) / 5
        return self.historical_vol * smile_factor * term_factor
    
    def update_historical_volatility(self) -> None:
        """Update historical volatility from underlying prices"""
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
    
    def evaluate_option(self, product: str, S: float, bid: float, 
                        T: float) -> Tuple[str, float, int]:
        """Evaluate if option should be sold based on IV premium"""
        if product not in self.price_history:
            return 'NONE', 0, 0
        strike = int(product.split('_')[1])
        if bid <= 0:
            return 'NONE', 0, 0
        
        vol_smile = self.get_vol_with_smile(strike, S, T)
        fair_price = BlackScholes.call_price(S, strike, T, vol_smile)
        if fair_price <= 0:
            return 'NONE', 0, 0
        
        premium_pct = (bid - fair_price) / fair_price
        
        if premium_pct >= IMPLIED_VOL_THRESHOLD:
            current_pos = self.positions.get(product, 0)
            max_pos = POSITION_LIMITS.get(product, 0)
            if current_pos <= -max_pos:
                return 'NONE', 0, 0
            
            confidence = min(0.95, premium_pct * 4 + 0.3)
            remaining = max_pos + current_pos
            size = min(60, remaining)
            
            if self.filled_positions[product] + size > max_pos:
                size = max_pos - self.filled_positions[product]
            
            if size > 0 and confidence > 0.3:
                return 'SELL', confidence, size
        
        return 'NONE', 0, 0
    
    def update_greeks(self, S: float, T: float) -> None:
        """Update net delta and vega from all positions"""
        self.net_delta = 0
        self.net_vega = 0
        for product, pos in self.positions.items():
            if product.startswith('VEV_') and pos != 0:
                strike = int(product.split('_')[1])
                iv = self.implied_vols.get(product, self.historical_vol)
                self.net_delta += pos * BlackScholes.delta_call(S, strike, T, iv)
                self.net_vega += pos * BlackScholes.vega(S, strike, T, iv)
    
    def delta_hedge(self, S: float, T: float, market_data: Dict) -> int:
        """Calculate delta hedge amount to maintain risk limits"""
        self.update_greeks(S, T)
        
        if abs(self.net_delta) <= MAX_DELTA_EXPOSURE:
            return 0
        
        if self.net_delta > MAX_DELTA_EXPOSURE:
            hedge_needed = self.net_delta - MAX_DELTA_EXPOSURE
        else:
            hedge_needed = self.net_delta + MAX_DELTA_EXPOSURE
        
        # Partial hedge (50%) to maintain directional edge
        hedge_needed = hedge_needed * 0.5
        hedge_needed = max(-HEDGE_THRESHOLD, min(HEDGE_THRESHOLD, hedge_needed))
        
        if abs(hedge_needed) < 10:
            return 0
        
        current_underlying = self.positions.get('VELVETFRUIT_EXTRACT', 0)
        
        if hedge_needed > 0:
            max_buy = POSITION_LIMITS['VELVETFRUIT_EXTRACT'] - current_underlying
            size = min(int(hedge_needed), max_buy, 50)
            return size if size > 0 else 0
        else:
            max_sell = POSITION_LIMITS['VELVETFRUIT_EXTRACT'] + current_underlying
            size = max(-int(abs(hedge_needed)), -max_sell, -50)
            return size if size < 0 else 0
    
    def evaluate_hydrogel(self, market_data: Dict) -> Tuple[str, float, int]:
        """HYDROGEL mean reversion using Bollinger Bands"""
        product = 'HYDROGEL_PACK'
        data = market_data.get(product, {})
        bid = data.get('bid', 0)
        ask = data.get('ask', 0)
        
        if bid == 0 or ask == 0:
            return 'NONE', 0, 0
        
        mid = (bid + ask) / 2
        prices = self.price_history.get(product, [])
        
        if len(prices) < 20:
            return 'NONE', 0, 0
        
        sma_20 = sum(prices[-20:]) / 20
        std_20 = np.std(prices[-20:])
        upper_band = sma_20 + 2 * std_20
        lower_band = sma_20 - 2 * std_20
        position = self.positions.get(product, 0)
        
        # Buy at lower band, sell at upper band
        if mid <= lower_band and position < POSITION_LIMITS[product]:
            size = min(40, POSITION_LIMITS[product] - position)
            if size > 0:
                return 'BUY', 0.8, size
        elif mid >= upper_band and position > -POSITION_LIMITS[product]:
            size = min(40, POSITION_LIMITS[product] + position)
            if size > 0:
                return 'SELL', 0.8, size
        
        return 'NONE', 0, 0
    
    def find_gamma_opportunities(self, S: float, T: float) -> List[Tuple[str, float]]:
        """Find strikes with high gamma for scalping"""
        opportunities = []
        for strike in STRIKES:
            product = f'VEV_{strike}'
            iv = self.implied_vols.get(product, self.historical_vol)
            gamma = BlackScholes.gamma(S, strike, T, iv)
            if gamma > 0.0002:
                opportunities.append((product, gamma))
        return sorted(opportunities, key=lambda x: -x[1])[:8]
    
    def cross_strike_arbitrage(self, S: float, T: float, market_data: Dict) -> List[Dict]:
        """Butterfly arbitrage between strikes"""
        trades = []
        prices = {}
        
        for strike in STRIKES:
            product = f'VEV_{strike}'
            data = market_data.get(product, {})
            bid = data.get('bid', 0)
            ask = data.get('ask', 0)
            if bid > 0 and ask > 0:
                prices[strike] = (bid + ask) / 2
        
        if len(prices) < 5:
            return trades
        
        for i in range(len(STRIKES) - 2):
            K1, K2, K3 = STRIKES[i], STRIKES[i+1], STRIKES[i+2]
            if K1 not in prices or K2 not in prices or K3 not in prices:
                continue
            
            butterfly = prices[K1] - 2 * prices[K2] + prices[K3]
            
            # Butterfly should be >= 0; if negative, arbitrage opportunity
            if butterfly < -2:
                trades.append({'product': f'VEV_{K1}', 'side': 'SELL', 
                              'price': market_data.get(f'VEV_{K1}', {}).get('bid', 0), 'volume': 10})
                trades.append({'product': f'VEV_{K2}', 'side': 'BUY', 
                              'price': market_data.get(f'VEV_{K2}', {}).get('ask', 0), 'volume': 20})
                trades.append({'product': f'VEV_{K3}', 'side': 'SELL', 
                              'price': market_data.get(f'VEV_{K3}', {}).get('bid', 0), 'volume': 10})
        
        return trades
    
    def run(self, market_data: Dict) -> List[Dict]:
        """Main trading function - called by IMC platform"""
        trades = []
        
        # Get underlying price
        underlying = market_data.get('VELVETFRUIT_EXTRACT', {})
        S = (underlying.get('bid', 0) + underlying.get('ask', 0)) / 2
        if S == 0:
            return []
        
        T = DAYS_TO_EXPIRY / ANNUALIZATION_FACTOR
        
        # Update price history
        for product, data in market_data.items():
            if product in self.price_history:
                mid = (data.get('bid', 0) + data.get('ask', 0)) / 2
                if mid > 0:
                    self.price_history[product].append(mid)
                    if len(self.price_history[product]) > 100:
                        self.price_history[product] = self.price_history[product][-100:]
        
        # Update volatility estimate
        self.update_historical_volatility()
        
        # 1. Sell overpriced options
        for product in list(self.price_history.keys()):
            if not product.startswith('VEV_'):
                continue
            data = market_data.get(product, {})
            bid = data.get('bid', 0)
            action, confidence, size = self.evaluate_option(product, S, bid, T)
            
            if action == 'SELL' and confidence > 0.3 and size > 0:
                trades.append({'product': product, 'side': 'SELL', 'price': bid, 'volume': size})
                self.positions[product] -= size
                self.filled_positions[product] += size
                self.total_trades += 1
                strike = int(product.split('_')[1])
                self.implied_vols[product] = self.calculate_implied_volatility(bid, S, strike, T)
        
        # 2. Delta hedging
        hedge_size = self.delta_hedge(S, T, market_data)
        if hedge_size != 0:
            underlying_data = market_data.get('VELVETFRUIT_EXTRACT', {})
            if hedge_size > 0:
                best_ask = underlying_data.get('ask', 0)
                if best_ask > 0:
                    trades.append({'product': 'VELVETFRUIT_EXTRACT', 'side': 'BUY', 
                                  'price': best_ask, 'volume': hedge_size})
                    self.positions['VELVETFRUIT_EXTRACT'] += hedge_size
                    self.total_trades += 1
            else:
                best_bid = underlying_data.get('bid', 0)
                if best_bid > 0:
                    trades.append({'product': 'VELVETFRUIT_EXTRACT', 'side': 'SELL', 
                                  'price': best_bid, 'volume': -hedge_size})
                    self.positions['VELVETFRUIT_EXTRACT'] += hedge_size
                    self.total_trades += 1
        
        # 3. Gamma scalping
        gamma_opportunities = self.find_gamma_opportunities(S, T)
        for product, gamma in gamma_opportunities:
            data = market_data.get(product, {})
            bid = data.get('bid', 0)
            current_pos = self.positions.get(product, 0)
            max_pos = POSITION_LIMITS.get(product, 0)
            
            if bid > 0 and current_pos > -max_pos:
                size = min(20, max_pos + current_pos)
                if size > 0:
                    trades.append({'product': product, 'side': 'SELL', 'price': bid, 'volume': size})
                    self.positions[product] -= size
                    self.total_trades += 1
        
        # 4. HYDROGEL mean reversion
        h_action, h_conf, h_size = self.evaluate_hydrogel(market_data)
        if h_action == 'BUY' and h_conf > 0.6 and h_size > 0:
            hydrogel_data = market_data.get('HYDROGEL_PACK', {})
            best_ask = hydrogel_data.get('ask', 0)
            if best_ask > 0:
                trades.append({'product': 'HYDROGEL_PACK', 'side': 'BUY', 
                              'price': best_ask, 'volume': h_size})
                self.positions['HYDROGEL_PACK'] += h_size
                self.total_trades += 1
        elif h_action == 'SELL' and h_conf > 0.6 and h_size > 0:
            hydrogel_data = market_data.get('HYDROGEL_PACK', {})
            best_bid = hydrogel_data.get('bid', 0)
            if best_bid > 0:
                trades.append({'product': 'HYDROGEL_PACK', 'side': 'SELL', 
                              'price': best_bid, 'volume': h_size})
                self.positions['HYDROGEL_PACK'] -= h_size
                self.total_trades += 1
        
        # 5. Cross-strike arbitrage
        arb_trades = self.cross_strike_arbitrage(S, T, market_data)
        trades.extend(arb_trades)
        
        return trades
