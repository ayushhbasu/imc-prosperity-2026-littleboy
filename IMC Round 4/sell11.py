"""
Round 4 - Adjusted Strategy (Should trade profitably)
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
    CONVERSION_LIMIT = 5
    MIN_ARBITRAGE_EDGE = 2  # Lowered from 5

    def __init__(self):
        self.mark_positions = []
        self.last_mark_trade_ts = 0

    def run(self, state: TradingState):
        result = {}
        
        # ============================================================
        # STRATEGY 1: Follow Mark (informed trader) - AGGRESSIVE
        # ============================================================
        mark_buy = 0
        mark_sell = 0
        mark_product = None
        mark_price = 0
        
        for product, trades in state.market_trades.items():
            for trade in trades:
                if trade.buyer == "Mark":
                    mark_buy += trade.quantity
                    mark_product = product
                    mark_price = trade.price
                    self.last_mark_trade_ts = state.timestamp
                if trade.seller == "Mark":
                    mark_sell += trade.quantity
                    mark_product = product
                    mark_price = trade.price
                    self.last_mark_trade_ts = state.timestamp
        
        # Follow Mark's direction (only if recent, within 100 timestamps)
        if state.timestamp - self.last_mark_trade_ts < 100:
            if mark_buy > mark_sell and mark_product:
                # Mark is buying - we buy too
                od = state.order_depths.get(mark_product)
                if od and od.buy_orders and od.sell_orders:
                    best_ask = min(od.sell_orders.keys())
                    pos = state.position.get(mark_product, 0)
                    limit = self.POSITION_LIMITS.get(mark_product, 50)
                    if pos < limit:
                        size = min(self.CONVERSION_LIMIT, limit - pos)
                        if size > 0:
                            result[mark_product] = [Order(mark_product, best_ask, size)]
            
            elif mark_sell > mark_buy and mark_product:
                # Mark is selling - we sell too
                od = state.order_depths.get(mark_product)
                if od and od.buy_orders and od.sell_orders:
                    best_bid = max(od.buy_orders.keys())
                    pos = state.position.get(mark_product, 0)
                    limit = self.POSITION_LIMITS.get(mark_product, 50)
                    if pos > -limit:
                        size = min(self.CONVERSION_LIMIT, limit + pos)
                        if size > 0:
                            result[mark_product] = [Order(mark_product, best_bid, -size)]
        
        # ============================================================
        # STRATEGY 2: HYDROGEL Arbitrage (lowered threshold)
        # ============================================================
        h_depth = state.order_depths.get("HYDROGEL_PACK")
        if h_depth and h_depth.buy_orders and h_depth.sell_orders:
            best_bid = max(h_depth.buy_orders.keys())
            best_ask = min(h_depth.sell_orders.keys())
            bid_vol = h_depth.buy_orders[best_bid]
            ask_vol = abs(h_depth.sell_orders[best_ask])
            
            obs = None
            if state.observations:
                obs = state.observations.conversionObservations.get("HYDROGEL_PACK")
            
            if obs:
                ex_bid = obs.bidPrice - obs.exportTariff - obs.transportFees
                ex_ask = obs.askPrice + obs.importTariff + obs.transportFees
                pos = state.position.get("HYDROGEL_PACK", 0)
                
                # Sell local when local bid > external ask
                if best_bid > ex_ask + self.MIN_ARBITRAGE_EDGE and pos > -self.POSITION_LIMITS["HYDROGEL_PACK"]:
                    size = min(self.CONVERSION_LIMIT, self.POSITION_LIMITS["HYDROGEL_PACK"] + pos, bid_vol)
                    if size > 0:
                        result["HYDROGEL_PACK"] = [Order("HYDROGEL_PACK", best_bid, -size)]
                
                # Buy local when local ask < external bid
                elif best_ask < ex_bid - self.MIN_ARBITRAGE_EDGE and pos < self.POSITION_LIMITS["HYDROGEL_PACK"]:
                    size = min(self.CONVERSION_LIMIT, self.POSITION_LIMITS["HYDROGEL_PACK"] - pos, ask_vol)
                    if size > 0:
                        result["HYDROGEL_PACK"] = [Order("HYDROGEL_PACK", best_ask, size)]
        
        # ============================================================
        # STRATEGY 3: Simple Market Making on VELVETFRUIT
        # ============================================================
        v_depth = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if v_depth and v_depth.buy_orders and v_depth.sell_orders:
            best_bid = max(v_depth.buy_orders.keys())
            best_ask = min(v_depth.sell_orders.keys())
            bid_vol = v_depth.buy_orders[best_bid]
            ask_vol = abs(v_depth.sell_orders[best_ask])
            pos = state.position.get("VELVETFRUIT_EXTRACT", 0)
            mid = (best_bid + best_ask) / 2
            
            # Simple mean reversion
            if not hasattr(self, 'price_history'):
                self.price_history = []
            
            self.price_history.append(mid)
            if len(self.price_history) > 20:
                self.price_history.pop(0)
            
            if len(self.price_history) >= 10:
                avg = sum(self.price_history) / len(self.price_history)
                
                if mid < avg - 2 and pos < self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"]:
                    size = min(3, self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"] - pos, ask_vol)
                    if size > 0:
                        result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", best_ask, size)]
                
                elif mid > avg + 2 and pos > -self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"]:
                    size = min(3, self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"] + pos, bid_vol)
                    if size > 0:
                        result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", best_bid, -size)]

        return result, 0, json.dumps({})