from datamodel import TradingState, Order
from typing import Dict, List

class Trader:
    def bid(self):
        return 50  # Safe bid
    
    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        result = {}
        
        for product in ['ASH_COATED_OSMIUM', 'INTARIAN_PEPPER_ROOT']:
            if product not in state.order_depths:
                result[product] = []
                continue
                
            order_depth = state.order_depths[product]
            position = state.position.get(product, 0)
            
            orders = []
            
            if not order_depth.buy_orders or not order_depth.sell_orders:
                result[product] = orders
                continue
            
            best_bid = max(order_depth.buy_orders.keys())
            best_ask = min(order_depth.sell_orders.keys())
            
            # Position-aware sizing
            space_to_buy = 80 - position
            space_to_sell = 80 + position
            
            # Conservative sizing
            buy_size = min(5, space_to_buy)
            sell_size = min(5, space_to_sell)
            
            # Market making
            if buy_size > 0:
                orders.append(Order(product, best_bid, buy_size))
            if sell_size > 0:
                orders.append(Order(product, best_ask, -sell_size))
            
            # Arbitrage
            if best_bid > best_ask:
                arb_size = min(3, space_to_buy, space_to_sell)
                if arb_size > 0:
                    orders.append(Order(product, best_ask, arb_size))
                    orders.append(Order(product, best_bid, -arb_size))
            
            result[product] = orders
        
        return result