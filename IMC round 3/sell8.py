import json
import math
import numpy as np
from typing import Dict, List, Tuple
from datamodel import Order, Symbol, TradingState

# Position limits
POSITION_LIMITS = {
    'HYDROGEL_PACK': 200,
    'VELVETFRUIT_EXTRACT': 200,
}

STRIKES = [4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500]
for strike in STRIKES:
    POSITION_LIMITS[f'VEV_{strike}'] = 300

TRADE_SIZE = 10

# LOWER THRESHOLDS - start with lower edges
MIN_EDGE = {
    'VEV_5100': 2,   # Was 5
    'VEV_5200': 3,   # Was 10
    'VEV_5300': 4,   # Was 15
    'VEV_5400': 5,   # Was 20
}

SELL_PRODUCTS = [
    ('VEV_5100', 5100, MIN_EDGE['VEV_5100']),
    ('VEV_5200', 5200, MIN_EDGE['VEV_5200']),
    ('VEV_5300', 5300, MIN_EDGE['VEV_5300']),
    ('VEV_5400', 5400, MIN_EDGE['VEV_5400']),
]

DAYS_TO_EXPIRY = 5
ANNUALIZATION_FACTOR = 252
DEBUG = True  # Enable debug logging


class Trader:
    def run(self, state: TradingState) -> Tuple[Dict[Symbol, List[Order]], int, str]:
        result = {}
        conversions = 0
        td = {}

        if state.traderData:
            try:
                td = json.loads(state.traderData)
            except:
                pass

        # Get underlying VFE mid price
        S = 0.0
        if 'VELVETFRUIT_EXTRACT' in state.order_depths:
            vd = state.order_depths['VELVETFRUIT_EXTRACT']
            if vd.buy_orders and vd.sell_orders:
                best_bid = max(vd.buy_orders)
                best_ask = min(vd.sell_orders)
                S = (best_bid + best_ask) / 2.0

        if S == 0:
            return result, conversions, json.dumps(td)

        # DEBUG: Print market state every 100 timestamps (estimate)
        if DEBUG and state.timestamp % 10000 == 0:
            print(f"\n=== TIMESTAMP {state.timestamp} ===")
            print(f"Velvetfruit: {S:.2f}")
            print("Current positions:")
            for product, pos in state.position.items():
                if pos != 0:
                    print(f"  {product}: {pos}")
            print("\nOption prices:")
            for product, strike, min_edge in SELL_PRODUCTS:
                depth = state.order_depths.get(product)
                if depth and depth.buy_orders:
                    best_bid = max(depth.buy_orders)
                    intrinsic = max(0, S - strike)
                    edge = best_bid - intrinsic
                    print(f"  {product}: bid={best_bid:.0f}, intrinsic={intrinsic:.0f}, edge={edge:.0f} (min={min_edge})")

        for product, strike, min_edge in SELL_PRODUCTS:
            if product not in state.order_depths:
                continue

            depth = state.order_depths[product]
            if not depth.buy_orders:
                continue

            best_bid = max(depth.buy_orders)
            bid_vol = depth.buy_orders[best_bid]

            intrinsic = max(0.0, S - strike)

            if intrinsic <= 0:
                continue

            edge = best_bid - intrinsic

            if edge <= min_edge:
                continue

            pos = state.position.get(product, 0)
            max_pos = POSITION_LIMITS[product]
            to_sell = max_pos + pos

            if to_sell <= 0:
                continue

            volume = min(TRADE_SIZE, to_sell, bid_vol)
            if volume > 0:
                orders = result.get(product, [])
                orders.append(Order(product, best_bid, -volume))
                result[product] = orders
                if DEBUG:
                    print(f"  ✓ SELL {volume} {product} @ {best_bid:.0f} (edge={edge:.0f})")

        return result, conversions, json.dumps(td)