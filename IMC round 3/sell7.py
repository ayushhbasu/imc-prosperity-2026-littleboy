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

# Minimum edge (overpriced-ness) required before we sell
MIN_EDGE = {
    'VEV_5100': 5,
    'VEV_5200': 10,
    'VEV_5300': 15,
    'VEV_5400': 20,
}

# Products to sell: only ITM options with enough extrinsic edge
SELL_PRODUCTS = [
    ('VEV_5100', 5100, MIN_EDGE['VEV_5100']),
    ('VEV_5200', 5200, MIN_EDGE['VEV_5200']),
    ('VEV_5300', 5300, MIN_EDGE['VEV_5300']),
    ('VEV_5400', 5400, MIN_EDGE['VEV_5400']),
]

DAYS_TO_EXPIRY = 5
ANNUALIZATION_FACTOR = 252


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
                S = (max(vd.buy_orders) + min(vd.sell_orders)) / 2.0

        if S == 0:
            return result, conversions, json.dumps(td)

        for product, strike, min_edge in SELL_PRODUCTS:
            if product not in state.order_depths:
                continue

            depth = state.order_depths[product]
            if not depth.buy_orders:
                continue

            best_bid = max(depth.buy_orders)
            bid_vol = depth.buy_orders[best_bid]

            # Intrinsic value of call option
            intrinsic = max(0.0, S - strike)

            # Skip if OTM (no intrinsic value)
            if intrinsic <= 0:
                continue

            # Edge = how overpriced the option is vs intrinsic
            edge = best_bid - intrinsic

            if edge <= min_edge:
                continue

            # Current position
            pos = state.position.get(product, 0)
            max_pos = POSITION_LIMITS[product]
            to_sell = max_pos + pos   # how much more we can short

            if to_sell <= 0:
                continue

            # Sell into the bid (someone is paying above intrinsic)
            volume = min(TRADE_SIZE, to_sell, bid_vol)
            if volume > 0:
                orders = result.get(product, [])
                orders.append(Order(product, best_bid, -volume))
                result[product] = orders

        return result, conversions, json.dumps(td)
