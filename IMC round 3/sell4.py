import json
from typing import Dict, List, Tuple
from datamodel import TradingState, Order

class Trader:
    def __init__(self):
        self.max_short = 500
        self.trade_size = 10
        self.positions = {
            'VEV_5100': 0,
            'VEV_5200': 0,
            'VEV_5300': 0,
            'VEV_5400': 0,
        }

    def run(self, state: TradingState) -> Tuple[Dict[str, List[Order]], int, str]:
        orders = {}
        conversions = 0

        # Load saved positions
        if state.traderData:
            try:
                saved = json.loads(state.traderData)
                self.positions.update(saved)
            except:
                pass

        # Get underlying mid price
        velvet_depth = state.order_depths.get("VELVETFRUIT_EXTRACT")
        if not velvet_depth or not velvet_depth.buy_orders or not velvet_depth.sell_orders:
            return orders, conversions, json.dumps(self.positions)

        best_bid_velvet = max(velvet_depth.buy_orders.keys())
        best_ask_velvet = min(velvet_depth.sell_orders.keys())
        velvet_mid = (best_bid_velvet + best_ask_velvet) / 2.0

        # Products to short (skip if OTM - no edge)
        sell_products = [
            ('VEV_5100', 5100, 5),
            ('VEV_5200', 5200, 10),
            ('VEV_5300', 5300, 15),
            ('VEV_5400', 5400, 20),
        ]

        for product, strike, min_edge in sell_products:
            depth = state.order_depths.get(product)
            if not depth or not depth.buy_orders:
                continue

            best_bid = max(depth.buy_orders.keys())
            current_short = self.positions.get(product, 0)

            # Only trade if option is ITM (has intrinsic value)
            intrinsic = max(0, velvet_mid - strike)
            if intrinsic <= 0:
                continue  # OTM options have no edge to sell

            edge = best_bid - intrinsic

            if edge > min_edge and current_short > -self.max_short:
                volume = min(self.trade_size, self.max_short + current_short)
                if volume > 0:
                    if product not in orders:
                        orders[product] = []
                    orders[product].append(Order(product, best_bid, -volume))
                    self.positions[product] = current_short - volume

        # Save positions for next timestamp
        trader_data = json.dumps(self.positions)

        return orders, conversions, trader_data