"""
Round 4 - Simplified Winning Strategy
Only trade HYDROGEL arbitrage and follow Mark
"""

from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
import json
from collections import defaultdict


class Trader:

    POSITION_LIMITS = {
        "HYDROGEL_PACK": 50,
        "VELVETFRUIT_EXTRACT": 50,
    }
    # Options - DO NOT TRADE (forces losses)
    CONVERSION_LIMIT = 5
    MIN_ARBITRAGE_EDGE = 5  # Higher threshold

    def __init__(self):
        self.trader_stats = defaultdict(lambda: {"buys": 0, "sells": 0})

    def run(self, state: TradingState):
        result = {}
        
        # Track Mark's trades
        mark_buy_volume = 0
        mark_sell_volume = 0
        
        for product, trades in state.market_trades.items():
            for trade in trades:
                if trade.buyer == "Mark":
                    mark_buy_volume += trade.quantity
                if trade.seller == "Mark":
                    mark_sell_volume += trade.quantity
        
        # ============================================================
        # STRATEGY 1: Follow Mark (informed trader)
        # ============================================================
        # If Mark is buying, we buy too (but smaller)
        if mark_buy_volume > mark_sell_volume + 50:
            od = state.order_depths.get("VELVETFRUIT_EXTRACT")
            if od and od.buy_orders and od.sell_orders:
                best_ask = min(od.sell_orders.keys())
                pos = state.position.get("VELVETFRUIT_EXTRACT", 0)
                if pos < self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"]:
                    size = min(self.CONVERSION_LIMIT, self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"] - pos)
                    if size > 0:
                        result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", best_ask, size)]
        
        # ============================================================
        # STRATEGY 2: HYDROGEL Arbitrage (high threshold)
        # ============================================================
        h_depth = state.order_depths.get("HYDROGEL_PACK")
        if h_depth and h_depth.buy_orders and h_depth.sell_orders:
            best_bid = max(h_depth.buy_orders.keys())
            best_ask = min(h_depth.sell_orders.keys())
            
            obs = None
            if state.observations:
                obs = state.observations.conversionObservations.get("HYDROGEL_PACK")
            
            if obs:
                ex_bid = obs.bidPrice - obs.exportTariff - obs.transportFees
                ex_ask = obs.askPrice + obs.importTariff + obs.transportFees
                pos = state.position.get("HYDROGEL_PACK", 0)
                
                # Only trade with 5+ point edge
                if best_bid > ex_ask + self.MIN_ARBITRAGE_EDGE and pos > -self.POSITION_LIMITS["HYDROGEL_PACK"]:
                    size = min(self.CONVERSION_LIMIT, self.POSITION_LIMITS["HYDROGEL_PACK"] + pos)
                    if size > 0:
                        result["HYDROGEL_PACK"] = [Order("HYDROGEL_PACK", best_bid, -size)]
                
                elif best_ask < ex_bid - self.MIN_ARBITRAGE_EDGE and pos < self.POSITION_LIMITS["HYDROGEL_PACK"]:
                    size = min(self.CONVERSION_LIMIT, self.POSITION_LIMITS["HYDROGEL_PACK"] - pos)
                    if size > 0:
                        result["HYDROGEL_PACK"] = [Order("HYDROGEL_PACK", best_ask, size)]
        
        # ============================================================
        # NO OPTIONS TRADING - THEY CAUSE LOSSES
        # ============================================================

        return result, 0, json.dumps({})