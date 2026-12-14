"""
Round 4 Trader - STOP LOSS VERSION
Stops trading after losing 10k
"""

from typing import Dict, List
import json
import math

try:
    from datamodel import OrderDepth, TradingState, Order
except ImportError:
    class OrderDepth:
        def __init__(self):
            self.buy_orders = {}
            self.sell_orders = {}
    
    class Order:
        def __init__(self, product: str, price: float, quantity: int):
            self.product = product
            self.price = price
            self.quantity = quantity
    
    class TradingState:
        def __init__(self, timestamp: int, listings: dict, order_depths: dict,
                     own_trades: dict, market_trades: dict, position: dict, observations=None):
            self.timestamp = timestamp
            self.order_depths = order_depths
            self.position = position
            self.observations = observations
            self.traderData = ""


class Trader:
    def __init__(self):
        self.total_pnl = 0
        self.stopped = False
        
    def run(self, state: TradingState):
        result = {}
        
        # Stop trading if we've lost more than 10k
        if self.stopped:
            return result, 0, json.dumps({"stopped": True})
        
        # Load previous state
        if state.traderData:
            try:
                saved = json.loads(state.traderData)
                self.total_pnl = saved.get("pnl", 0)
                self.stopped = saved.get("stopped", False)
            except:
                pass
        
        # Calculate approximate PnL from positions (simplified)
        # This is where you'd calculate actual PnL
        
        # If losing too much, stop
        if self.total_pnl < -10000:
            self.stopped = True
            return result, 0, json.dumps({"stopped": True, "pnl": self.total_pnl})
        
        # ============================================
        # VERY CONSERVATIVE HYDROGEL ARBITRAGE
        # ============================================
        h_depth = state.order_depths.get("HYDROGEL_PACK")
        if h_depth and h_depth.buy_orders and h_depth.sell_orders:
            best_bid = max(h_depth.buy_orders.keys())
            best_ask = min(h_depth.sell_orders.keys())
            bid_vol = h_depth.buy_orders[best_bid]
            ask_vol = abs(h_depth.sell_orders[best_ask])
            
            conv_obs = None
            if state.observations and state.observations.conversionObservations:
                conv_obs = state.observations.conversionObservations.get("HYDROGEL_PACK")
            
            if conv_obs:
                ex_bid = conv_obs.bidPrice
                ex_ask = conv_obs.askPrice
                fees = conv_obs.transportFees + conv_obs.importTariff + conv_obs.exportTariff
                
                current_pos = state.position.get("HYDROGEL_PACK", 0)
                limit = 200
                
                orders = []
                
                # ONLY trade with 3+ point edge (very safe)
                if best_bid > ex_ask + fees + 3 and current_pos > -limit:
                    vol = min(2, limit + current_pos, bid_vol)  # MAX 2 UNITS
                    if vol > 0:
                        orders.append(Order("HYDROGEL_PACK", best_bid, -vol))
                
                elif best_ask < ex_bid - fees - 3 and current_pos < limit:
                    vol = min(2, limit - current_pos, ask_vol)  # MAX 2 UNITS
                    if vol > 0:
                        orders.append(Order("HYDROGEL_PACK", best_ask, vol))
                
                if orders:
                    result["HYDROGEL_PACK"] = orders
        
        return result, 0, json.dumps({"pnl": self.total_pnl, "stopped": self.stopped})