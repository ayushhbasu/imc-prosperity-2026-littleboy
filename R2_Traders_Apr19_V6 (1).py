from datamodel import TradingState, Order
from typing import Dict, List

class Trader:
    def __init__(self):
        # Track performance for debugging
        self.last_print_time = 0
        self.total_trades = 0
        
    def bid(self):
        """
        Market Access Fee bid
        Set to 50 - safe amount that will likely be accepted
        Don't overpay for market access
        """
        return 50
    
    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        """
        Main trading logic - SIMPLIFIED for reliability
        """
        result = {}
        
        # Log performance every 5000 timestamps for debugging
        if state.timestamp - self.last_print_time >= 5000:
            print(f"\n=== TIMESTAMP: {state.timestamp} ===")
            for product in ['ASH_COATED_OSMIUM', 'INTARIAN_PEPPER_ROOT']:
                pos = state.position.get(product, 0)
                print(f"{product}: Position={pos}")
            print(f"Total trades executed: {self.total_trades}")
            self.last_print_time = state.timestamp
        
        # Process each product
        for product in ['ASH_COATED_OSMIUM', 'INTARIAN_PEPPER_ROOT']:
            # Skip if no order book data
            if product not in state.order_depths:
                result[product] = []
                continue
                
            order_depth = state.order_depths[product]
            position = state.position.get(product, 0)
            position_limit = 80
            
            orders = []
            
            # Check if we have both bids and asks in the order book
            if not order_depth.buy_orders or not order_depth.sell_orders:
                result[product] = orders
                continue
            
            # Get best bid and ask prices
            best_bid = max(order_depth.buy_orders.keys())
            best_ask = min(order_depth.sell_orders.keys())
            
            # Calculate available position space
            space_to_buy = position_limit - position
            space_to_sell = position_limit + position
            
            # CONSERVATIVE ORDER SIZING
            # Use smaller orders when near limits
            if abs(position) > 70:
                # Very close to limit - trade very small
                max_order_size = 2
            elif abs(position) > 60:
                # Getting close - trade small
                max_order_size = 4
            else:
                # Safe distance - trade normal size
                max_order_size = 8
            
            # Calculate safe order volumes
            buy_volume = min(max_order_size, space_to_buy)
            sell_volume = min(max_order_size, space_to_sell)
            
            # STRATEGY 1: Market Making at best prices
            # Place bid at best bid price
            if buy_volume > 0:
                orders.append(Order(product, best_bid, buy_volume))
                self.total_trades += 1
                
            # Place ask at best ask price
            if sell_volume > 0:
                orders.append(Order(product, best_ask, -sell_volume))
                self.total_trades += 1
            
            # STRATEGY 2: Risk-free arbitrage
            # If best bid > best ask, we have guaranteed profit
            if best_bid > best_ask:
                # Calculate maximum arbitrage volume
                arb_buy_volume = min(
                    order_depth.sell_orders[best_ask],  # Available at ask
                    space_to_buy,                        # Position limit
                    5                                    # Cap at 5 units
                )
                arb_sell_volume = min(
                    order_depth.buy_orders[best_bid],   # Available at bid
                    space_to_sell,                       # Position limit
                    5                                    # Cap at 5 units
                )
                arb_volume = min(arb_buy_volume, arb_sell_volume)
                
                if arb_volume > 0:
                    # Buy at ask, sell at bid - risk-free profit!
                    orders.append(Order(product, best_ask, arb_volume))
                    orders.append(Order(product, best_bid, -arb_volume))
                    self.total_trades += 2
                    
                    if state.timestamp - self.last_print_time < 5000:
                        print(f"ARBITRAGE! {product}: Buy {best_ask}, Sell {best_bid}, Profit {best_bid - best_ask}")
            
            # STRATEGY 3: Mean reversion when position is extreme
            # If we're too long, add extra sell orders
            if position > 50 and sell_volume > 0:
                extra_sell = min(3, space_to_sell)
                if extra_sell > 0:
                    orders.append(Order(product, best_ask - 1, -extra_sell))
                    self.total_trades += 1
                    
            # If we're too short, add extra buy orders
            if position < -50 and buy_volume > 0:
                extra_buy = min(3, space_to_buy)
                if extra_buy > 0:
                    orders.append(Order(product, best_bid + 1, extra_buy))
                    self.total_trades += 1
            
            # Remove duplicate orders (keep the most aggressive)
            unique_orders = {}
            for order in orders:
                key = (order.price, order.quantity > 0)  # Buy vs sell
                if key not in unique_orders:
                    unique_orders[key] = order
                else:
                    # Combine volumes for same price
                    existing = unique_orders[key]
                    existing.quantity += order.quantity
                    unique_orders[key] = existing
            
            result[product] = list(unique_orders.values())
        
        # Final position check - warn if dangerous
        for product in ['ASH_COATED_OSMIUM', 'INTARIAN_PEPPER_ROOT']:
            pos = state.position.get(product, 0)
            if abs(pos) > 75:
                print(f"⚠️ WARNING: {product} position {pos} is near limit 80!")
        
        return result