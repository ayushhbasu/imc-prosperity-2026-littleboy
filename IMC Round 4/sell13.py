"""
Round 4 - Forced Trading Strategy (Will definitely trade)
"""

from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
import json


class Trader:

    POSITION_LIMITS = {
        "HYDROGEL_PACK": 50,
        "VELVETFRUIT_EXTRACT": 50,
    }
    CONVERSION_LIMIT = 5

    def __init__(self):
        self.price_history = []
        self.trade_count = 0

    def run(self, state: TradingState):
        result = {}
        self.trade_count += 1
        
        # Debug: Print every 1000 timestamps to confirm it's running
        if self.trade_count % 1000 == 0:
            print(f"Timestamp: {state.timestamp}, Running...", flush=True)
        
        # ============================================================
        # STRATEGY 1: Simple Spread Capture on VELVETFRUIT
        # ============================================================
        v_depth = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if v_depth and v_depth.buy_orders and v_depth.sell_orders:
            best_bid = max(v_depth.buy_orders.keys())
            best_ask = min(v_depth.sell_orders.keys())
            bid_vol = v_depth.buy_orders[best_bid]
            ask_vol = abs(v_depth.sell_orders[best_ask])
            pos = state.position.get("VELVETFRUIT_EXTRACT", 0)
            
            # Trade if there's ANY spread
            if best_ask > best_bid and bid_vol > 0 and ask_vol > 0:
                # Buy at bid, sell at ask - capture spread
                if pos < self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"]:
                    size = min(2, self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"] - pos, ask_vol)
                    if size > 0:
                        result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", best_ask, size)]
                        print(f"  BUY {size} VELVETFRUIT at {best_ask}", flush=True)
        
        # ============================================================
        # STRATEGY 2: Follow Market Imbalance
        # ============================================================
        for product in ["HYDROGEL_PACK", "VELVETFRUIT_EXTRACT"]:
            depth = state.order_depths.get(product)
            if depth and depth.buy_orders and depth.sell_orders:
                best_bid = max(depth.buy_orders.keys())
                best_ask = min(depth.sell_orders.keys())
                bid_vol = depth.buy_orders[best_bid]
                ask_vol = abs(depth.sell_orders[best_ask])
                total_vol = bid_vol + ask_vol
                imbalance = (bid_vol - ask_vol) / total_vol if total_vol > 0 else 0
                pos = state.position.get(product, 0)
                limit = self.POSITION_LIMITS.get(product, 50)
                
                # Strong buy pressure (imbalance > 0.3)
                if imbalance > 0.3 and pos < limit:
                    size = min(3, limit - pos, ask_vol)
                    if size > 0:
                        result[product] = [Order(product, best_ask, size)]
                        print(f"  BUY {size} {product} (imbalance={imbalance:.2f})", flush=True)
                
                # Strong sell pressure (imbalance < -0.3)
                elif imbalance < -0.3 and pos > -limit:
                    size = min(3, limit + pos, bid_vol)
                    if size > 0:
                        result[product] = [Order(product, best_bid, -size)]
                        print(f"  SELL {size} {product} (imbalance={imbalance:.2f})", flush=True)
        
        # ============================================================
        # STRATEGY 3: Mean Reversion on Price
        # ============================================================
        v_depth = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if v_depth and v_depth.buy_orders and v_depth.sell_orders:
            mid = (max(v_depth.buy_orders.keys()) + min(v_depth.sell_orders.keys())) / 2
            self.price_history.append(mid)
            if len(self.price_history) > 20:
                self.price_history.pop(0)
            
            if len(self.price_history) >= 10:
                avg = sum(self.price_history) / len(self.price_history)
                pos = state.position.get("VELVETFRUIT_EXTRACT", 0)
                
                # Price below average - BUY
                if mid < avg - 1 and pos < self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"]:
                    best_ask = min(v_depth.sell_orders.keys())
                    ask_vol = abs(v_depth.sell_orders[best_ask])
                    size = min(3, self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"] - pos, ask_vol)
                    if size > 0:
                        result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", best_ask, size)]
                        print(f"  BUY {size} VELVETFRUIT (mean reversion, mid={mid:.1f}, avg={avg:.1f})", flush=True)
                
                # Price above average - SELL
                elif mid > avg + 1 and pos > -self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"]:
                    best_bid = max(v_depth.buy_orders.keys())
                    bid_vol = v_depth.buy_orders[best_bid]
                    size = min(3, self.POSITION_LIMITS["VELVETFRUIT_EXTRACT"] + pos, bid_vol)
                    if size > 0:
                        result["VELVETFRUIT_EXTRACT"] = [Order("VELVETFRUIT_EXTRACT", best_bid, -size)]
                        print(f"  SELL {size} VELVETFRUIT (mean reversion, mid={mid:.1f}, avg={avg:.1f})", flush=True)

        return result, 0, json.dumps({})