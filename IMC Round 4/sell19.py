from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
import jsonpickle


class Trader:

    POSITION_LIMITS = {
        "VELVETFRUIT_EXTRACT": 200,
        "HYDROGEL_PACK": 200,
    }
    
    # Add all 10 VEV options with limit 300 (but we won't trade them)
    for k in [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]:
        POSITION_LIMITS[f"VEV_{k}"] = 300

    CONVERSION_LIMIT = 10

    def hydrogel(self, state: TradingState):
        product = "HYDROGEL_PACK"
        od = state.order_depths.get(product)
        obs = state.observations.conversionObservations.get(product)

        # Need both local order book and conversion observations
        if not od or not obs:
            return [], 0

        # Get best bid/ask locally
        if not od.buy_orders or not od.sell_orders:
            return [], 0
            
        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)

        # External prices after fees
        ex_bid = obs.bidPrice - obs.exportTariff - obs.transportFees
        ex_ask = obs.askPrice + obs.importTariff + obs.transportFees

        pos = state.position.get(product, 0)
        limit = self.POSITION_LIMITS[product]

        orders = []
        conversions = 0

        # ARBITRAGE: Sell local when local bid > external ask
        if best_bid > ex_ask + 1:
            size = min(self.CONVERSION_LIMIT, limit + pos)
            if size > 0:
                orders.append(Order(product, best_bid, -size))
                conversions = size

        # ARBITRAGE: Buy local when local ask < external bid
        elif best_ask < ex_bid - 1:
            size = min(self.CONVERSION_LIMIT, limit - pos)
            if size > 0:
                orders.append(Order(product, best_ask, size))
                conversions = -size

        return orders, conversions

    def run(self, state: TradingState):
        result = {}
        
        # ONLY trade Hydrogel - it's your only profitable product
        h_orders, conv = self.hydrogel(state)
        if h_orders:
            result["HYDROGEL_PACK"] = h_orders
        
        # NO VEV options trading
        # NO VELVETFRUIT_EXTRACT trading
        # Just pure, risk-free Hydrogel arbitrage
        
        return result, conv, jsonpickle.encode({})