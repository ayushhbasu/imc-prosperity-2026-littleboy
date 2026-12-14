"""
Round 4 - Contrarian Strategy (Do opposite of Mark)
"""

from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
import json
from collections import defaultdict


class Trader:

    POSITION_LIMITS = {
        "HYDROGEL_PACK": 30,  # Reduced
        "VELVETFRUIT_EXTRACT": 30,
    }
    CONVERSION_LIMIT = 3  # Smaller trades
    MIN_ARBITRAGE_EDGE = 3  # Medium threshold

    def __init__(self):
        self.price_history = []
        self.last_mark_trade_ts = 0

    def run(self, state: TradingState):
        result = {}
        
        # ============================================================
        # STRATEGY 1: DO OPPOSITE OF MARK (Contrarian)
        # ============================================================
        mark_buy = 0
        mark_sell = 0
        mark_product = None
        
        for product, trades in state.market_trades.items():
            for trade in trades:
                if trade.buyer == "Mark":
                    mark_buy += trade.quantity
                    mark_product = product
                    self.last_mark_trade_ts = state.timestamp
                if trade.seller == "Mark":
                    mark_sell += trade.quantity
                    mark_product = product
                    self.last_mark_trade_ts = state.timestamp
        
        # DO THE OPPOSITE of Mark (he might be losing money)
        if state.timestamp - self.last_mark_trade_ts < 50:
            if mark_buy > mark_sell and mark_product:
                # Mark is buying - WE SELL (opposite)
                od = state.order_depths.get(mark_product)
                if od and od.buy_orders and od.sell_orders:
                    best_bid = max(od.buy_orders.keys())
                    pos = state.position.get(mark_product, 0)
                    limit = self.POSITION_LIMITS.get(mark_product, 30)
                    if pos > -limit:
                        size = min(self.CONVERSION_LIMIT, limit + pos)
                        if size > 0:
                            result[mark_product] = [Order(mark_product, best_bid, -size)]
            
            elif mark_sell > mark_buy and mark_product:
                # Mark is selling - WE BUY (opposite)
                od = state.order_depths.get(mark_product)
                if od and od.buy_orders and od.sell_orders:
                    best_ask = min(od.sell_orders.keys())
                    pos = state.position.get(mark_product, 0)
                    limit = self.POSITION_LIMITS.get(mark_product, 30)
                    if pos < limit:
                        size = min(self.CONVERSION_LIMIT, limit - pos)
                        if size > 0:
                            result[mark_product] = [Order(mark_product, best_ask, size)]
        
        # ============================================================
        # STRATEGY 2: HYDROGEL Arbitrage (only clear edges)
        # ============================================================
        h_depth = state.order_depths.get("HYDROGEL_PACK")
        if h_depth and h_depth.buy_orders and h_depth.sell_orders:
            best_bid = max(h_depth.buy_orders.keys())
            best_ask = min(h_depth.sell_orders.keys())
            bid_vol = h_depth.buy_orders[best_bid]
            ask_vol = abs(h_depth.sell_orders[best_ask])
            spread = best_ask - best_bid
            
            obs = None
            if state.observations:
                obs = state.observations.conversionObservations.get("HYDROGEL_PACK")
            
            if obs:
                ex_bid = obs.bidPrice - obs.exportTariff - obs.transportFees
                ex_ask = obs.askPrice + obs.importTariff + obs.transportFees
                pos = state.position.get("HYDROGEL_PACK", 0)
                
                # Higher threshold for safety (3 points)
                sell_edge = best_bid - ex_ask
                buy_edge = ex_bid - best_ask
                
                # Sell local (arbitrage out)
                if sell_edge > self.MIN_ARBITRAGE_EDGE and pos > -self.POSITION_LIMITS["HYDROGEL_PACK"] and bid_vol > 0:
                    size = min(self.CONVERSION_LIMIT, self.POSITION_LIMITS["HYDROGEL_PACK"] + pos, bid_vol)
                    if size > 0:
                        result["HYDROGEL_PACK"] = [Order("HYDROGEL_PACK", best_bid, -size)]
                
                # Buy local (arbitrage in)
                elif buy_edge > self.MIN_ARBITRAGE_EDGE and pos < self.POSITION_LIMITS["HYDROGEL_PACK"] and ask_vol > 0:
                    size = min(self.CONVERSION_LIMIT, self.POSITION_LIMITS["HYDROGEL_PACK"] - pos, ask_vol)
                    if size > 0:
                        result["HYDROGEL_PACK"] = [Order("HYDROGEL_PACK", best_ask, size)]
        
        # ============================================================
        # STRATEGY 3: No market making (too risky)
        # ============================================================
        # Removed - was causing losses

        return result, 0, json.dumps({})