from datamodel import TradingState, Order
from typing import Dict, List, Tuple, Optional
from collections import deque
import math

class Trader:
    def __init__(self):
        # Market Access Fee
        self.bid_amount = 50
        
        # Technical indicators storage
        self.price_history = {
            'ASH_COATED_OSMIUM': deque(maxlen=100),
            'INTARIAN_PEPPER_ROOT': deque(maxlen=100)
        }
        
        self.volume_history = {
            'ASH_COATED_OSMIUM': deque(maxlen=100),
            'INTARIAN_PEPPER_ROOT': deque(maxlen=100)
        }
        
        # For RSI calculation (14-period typical)
        self.price_changes = {
            'ASH_COATED_OSMIUM': deque(maxlen=14),
            'INTARIAN_PEPPER_ROOT': deque(maxlen=14)
        }
        
        # Track high/low for support/resistance
        self.daily_high = {'ASH_COATED_OSMIUM': 0, 'INTARIAN_PEPPER_ROOT': 0}
        self.daily_low = {'ASH_COATED_OSMIUM': float('inf'), 'INTARIAN_PEPPER_ROOT': float('inf')}
        
        # Moving averages
        self.sma_20 = {'ASH_COATED_OSMIUM': 0, 'INTARIAN_PEPPER_ROOT': 0}
        self.sma_50 = {'ASH_COATED_OSMIUM': 0, 'INTARIAN_PEPPER_ROOT': 0}
        
        # Support/resistance levels (from order book analysis)
        self.support_levels = {'ASH_COATED_OSMIUM': [], 'INTARIAN_PEPPER_ROOT': []}
        self.resistance_levels = {'ASH_COATED_OSMIUM': [], 'INTARIAN_PEPPER_ROOT': []}
        
        # Performance tracking
        self.last_print_time = 0
        self.total_trades = 0
        
    def bid(self):
        return self.bid_amount
    
    def calculate_rsi(self, product: str, current_price: float) -> float:
        """Calculate 14-period RSI"""
        if len(self.price_changes[product]) < 14:
            return 50.0  # Neutral if not enough data
        
        gains = []
        losses = []
        
        for change in self.price_changes[product]:
            if change >= 0:
                gains.append(change)
                losses.append(0)
            else:
                gains.append(0)
                losses.append(abs(change))
        
        avg_gain = sum(gains) / 14
        avg_loss = sum(losses) / 14
        
        if avg_loss == 0:
            return 100.0
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def calculate_moving_averages(self, product: str) -> Tuple[float, float]:
        """Calculate 20 and 50 period SMAs"""
        prices = list(self.price_history[product])
        
        if len(prices) >= 20:
            self.sma_20[product] = sum(prices[-20:]) / 20
        
        if len(prices) >= 50:
            self.sma_50[product] = sum(prices[-50:]) / 50
        
        return self.sma_20[product], self.sma_50[product]
    
    def find_support_resistance(self, order_depth, product: str) -> Tuple[Optional[int], Optional[int]]:
        """
        Find support and resistance levels from order book
        Support: Price level with high bid volume concentration
        Resistance: Price level with high ask volume concentration
        """
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return None, None
        
        # Group orders by price levels
        bid_levels = sorted(order_depth.buy_orders.items(), reverse=True)
        ask_levels = sorted(order_depth.sell_orders.items())
        
        # Find support (strong bid level)
        support = None
        max_bid_volume = 0
        for price, volume in bid_levels[:5]:  # Look at top 5 bid levels
            if volume > max_bid_volume:
                max_bid_volume = volume
                support = price
        
        # Find resistance (strong ask level)
        resistance = None
        max_ask_volume = 0
        for price, volume in ask_levels[:5]:  # Look at top 5 ask levels
            if volume > max_ask_volume:
                max_ask_volume = volume
                resistance = price
        
        # Update historical levels
        if support:
            self.support_levels[product].append(support)
            # Keep last 10 levels
            self.support_levels[product] = self.support_levels[product][-10:]
        
        if resistance:
            self.resistance_levels[product].append(resistance)
            self.resistance_levels[product] = self.resistance_levels[product][-10:]
        
        return support, resistance
    
    def calculate_bollinger_bands(self, product: str, current_price: float) -> Tuple[float, float, float]:
        """Calculate Bollinger Bands (20-period, 2 standard deviations)"""
        prices = list(self.price_history[product])
        
        if len(prices) < 20:
            return current_price, current_price * 0.98, current_price * 1.02
        
        # Calculate SMA
        sma = sum(prices[-20:]) / 20
        
        # Calculate standard deviation
        variance = sum((p - sma) ** 2 for p in prices[-20:]) / 20
        std_dev = math.sqrt(variance)
        
        upper_band = sma + (2 * std_dev)
        lower_band = sma - (2 * std_dev)
        
        return sma, upper_band, lower_band
    
    def calculate_vwap(self, product: str, order_depth) -> Optional[float]:
        """Calculate Volume Weighted Average Price from order book"""
        total_value = 0
        total_volume = 0
        
        # Include both bids and asks
        for price, volume in order_depth.buy_orders.items():
            total_value += price * volume
            total_volume += volume
        
        for price, volume in order_depth.sell_orders.items():
            total_value += price * volume
            total_volume += volume
        
        if total_volume == 0:
            return None
        
        return total_value / total_volume
    
    def update_indicators(self, product: str, price: float, volume: int):
        """Update all technical indicators with new data"""
        # Update price history
        self.price_history[product].append(price)
        self.volume_history[product].append(volume)
        
        # Update daily high/low
        self.daily_high[product] = max(self.daily_high[product], price)
        self.daily_low[product] = min(self.daily_low[product], price)
        
        # Update price changes for RSI
        if len(self.price_history[product]) >= 2:
            prev_price = list(self.price_history[product])[-2]
            change = price - prev_price
            self.price_changes[product].append(change)
    
    def get_trading_signal(self, product: str, rsi: float, sma_20: float, sma_50: float,
                          upper_band: float, lower_band: float, current_price: float,
                          support: Optional[int], resistance: Optional[int]) -> Tuple[str, float]:
        """
        Generate trading signal based on multiple indicators
        Returns: (signal, confidence) where signal is 'BUY', 'SELL', or 'NEUTRAL'
        """
        signals = []
        
        # RSI signals (overbought/oversold)
        if rsi < 30:
            signals.append(('BUY', 0.8))  # Oversold - buy signal
        elif rsi > 70:
            signals.append(('SELL', 0.8))  # Overbought - sell signal
        elif rsi < 40:
            signals.append(('BUY', 0.4))
        elif rsi > 60:
            signals.append(('SELL', 0.4))
        
        # Moving Average signals (golden/death cross)
        if sma_20 > 0 and sma_50 > 0:
            if sma_20 > sma_50 and current_price > sma_20:
                signals.append(('BUY', 0.7))  # Bullish trend
            elif sma_20 < sma_50 and current_price < sma_20:
                signals.append(('SELL', 0.7))  # Bearish trend
        
        # Bollinger Band signals
        if current_price < lower_band:
            signals.append(('BUY', 0.9))  # Price below lower band - strong buy
        elif current_price > upper_band:
            signals.append(('SELL', 0.9))  # Price above upper band - strong sell
        
        # Support/Resistance signals
        if support and current_price <= support * 1.002:  # Near support
            signals.append(('BUY', 0.6))
        if resistance and current_price >= resistance * 0.998:  # Near resistance
            signals.append(('SELL', 0.6))
        
        # Aggregate signals
        if not signals:
            return 'NEUTRAL', 0.0
        
        buy_confidence = sum(conf for sig, conf in signals if sig == 'BUY')
        sell_confidence = sum(conf for sig, conf in signals if sig == 'SELL')
        
        if buy_confidence > sell_confidence:
            return 'BUY', buy_confidence / len([s for s in signals if s[0] == 'BUY'])
        elif sell_confidence > buy_confidence:
            return 'SELL', sell_confidence / len([s for s in signals if s[0] == 'SELL'])
        else:
            return 'NEUTRAL', 0.0
    
    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        result = {}
        
        for product in ['ASH_COATED_OSMIUM', 'INTARIAN_PEPPER_ROOT']:
            if product not in state.order_depths:
                result[product] = []
                continue
                
            order_depth = state.order_depths[product]
            position = state.position.get(product, 0)
            position_limit = 80
            
            orders = []
            
            if not order_depth.buy_orders or not order_depth.sell_orders:
                result[product] = orders
                continue
            
            # Get best prices
            best_bid = max(order_depth.buy_orders.keys())
            best_ask = min(order_depth.sell_orders.keys())
            mid_price = (best_bid + best_ask) / 2
            
            # Update technical indicators
            self.update_indicators(product, mid_price, 
                                  order_depth.buy_orders[best_bid] + order_depth.sell_orders[best_ask])
            
            # Calculate all indicators
            rsi = self.calculate_rsi(product, mid_price)
            sma_20, sma_50 = self.calculate_moving_averages(product)
            vwap = self.calculate_vwap(product, order_depth)
            sma, upper_band, lower_band = self.calculate_bollinger_bands(product, mid_price)
            support, resistance = self.find_support_resistance(order_depth, product)
            
            # Get trading signal
            signal, confidence = self.get_trading_signal(
                product, rsi, sma_20, sma_50, upper_band, lower_band, 
                mid_price, support, resistance
            )
            
            # Calculate position space
            space_to_buy = position_limit - position
            space_to_sell = position_limit + position
            
            # Dynamic sizing based on confidence and position
            if confidence > 0.7:
                max_order_size = 15
            elif confidence > 0.4:
                max_order_size = 10
            else:
                max_order_size = 5
            
            # Adjust for position limits
            if abs(position) > 60:
                max_order_size = 3
            
            # Execute based on signal
            if signal == 'BUY' and space_to_buy > 0:
                buy_volume = min(max_order_size, space_to_buy)
                # Place buy order slightly above best bid to ensure execution
                buy_price = best_bid + 1 if best_bid + 1 < best_ask else best_bid
                orders.append(Order(product, buy_price, buy_volume))
                self.total_trades += 1
                
            elif signal == 'SELL' and space_to_sell > 0:
                sell_volume = min(max_order_size, space_to_sell)
                # Place sell order slightly below best ask to ensure execution
                sell_price = best_ask - 1 if best_ask - 1 > best_bid else best_ask
                orders.append(Order(product, sell_price, -sell_volume))
                self.total_trades += 1
            
            # Always provide liquidity (market making) when no strong signal
            else:
                # Conservative market making
                buy_volume = min(5, space_to_buy)
                sell_volume = min(5, space_to_sell)
                
                if buy_volume > 0:
                    orders.append(Order(product, best_bid, buy_volume))
                    self.total_trades += 1
                if sell_volume > 0:
                    orders.append(Order(product, best_ask, -sell_volume))
                    self.total_trades += 1
            
            # Arbitrage when risk-free
            if best_bid > best_ask:
                arb_volume = min(3, space_to_buy, space_to_sell)
                if arb_volume > 0:
                    orders.append(Order(product, best_ask, arb_volume))
                    orders.append(Order(product, best_bid, -arb_volume))
                    self.total_trades += 2
            
            # Remove duplicate orders
            unique_orders = {}
            for order in orders:
                key = (order.price, order.quantity > 0)
                if key not in unique_orders:
                    unique_orders[key] = order
                else:
                    unique_orders[key].quantity += order.quantity
            
            result[product] = list(unique_orders.values())
            
            # Debug logging
            if state.timestamp - self.last_print_time >= 10000:
                print(f"\n=== {product} at {state.timestamp} ===")
                print(f"Price: {mid_price:.2f}")
                print(f"RSI: {rsi:.1f}")
                print(f"SMA20: {sma_20:.2f}, SMA50: {sma_50:.2f}")
                print(f"Bollinger: Upper={upper_band:.2f}, Lower={lower_band:.2f}")
                print(f"Signal: {signal} (confidence: {confidence:.2f})")
                print(f"Position: {position}, Orders: {len(orders)}")
        
        # Periodic summary
        if state.timestamp - self.last_print_time >= 10000:
            print(f"\n=== SUMMARY at {state.timestamp} ===")
            for product in ['ASH_COATED_OSMIUM', 'INTARIAN_PEPPER_ROOT']:
                pos = state.position.get(product, 0)
                print(f"{product}: Position={pos}")
            print(f"Total trades executed: {self.total_trades}")
            self.last_print_time = state.timestamp
        
        return result