from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
import jsonpickle


class Trader:

    POSITION_LIMITS = {
        "VELVETFRUIT_EXTRACT": 200,
        "HYDROGEL_PACK": 200,
    }
    
    for k in [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]:
        POSITION_LIMITS[f"VEV_{k}"] = 300

    CONVERSION_LIMIT = 10

    def run(self, state: TradingState):
        result = {}
        conversions = 0
        
        # ONLY HYDROGEL CONVERSION ARBITRAGE
        product = "HYDROGEL_PACK"
        od = state.order_depths.get(product)
        obs = state.observations.conversionObservations.get(product)

        if od and obs and od.buy_orders and od.sell_orders:
            best_bid = max(od.buy_orders)
            best_ask = min(od.sell_orders)
            
            ex_bid = obs.bidPrice - obs.exportTariff - obs.transportFees
            ex_ask = obs.askPrice + obs.importTariff + obs.transportFees
            
            pos = state.position.get(product, 0)
            limit = self.POSITION_LIMITS[product]
            
            # Sell local to external
            if best_bid > ex_ask and pos > -limit:
                size = min(self.CONVERSION_LIMIT, limit + pos)
                if size > 0:
                    result[product] = [Order(product, best_bid, -size)]
                    conversions = size
            
            # Buy local from external
            elif best_ask < ex_bid and pos < limit:
                size = min(self.CONVERSION_LIMIT, limit - pos)
                if size > 0:
                    result[product] = [Order(product, best_ask, size)]
                    conversions = -size
        
        # NO OTHER PRODUCTS - just conversions
        # This ensures you never lose on options or underlying
        
        return result, conversions, jsonpickle.encode({})