"""
trader_optimized.py — optimized version of trader.py

Benchmark (backtest on ROUND_2 days -1, 0, 1):
    Original trader.py         →  Total 296,137   (Ash +56,795, Pepper +239,342)
    trader_optimized.py        →  Total 302,627   (Ash +63,285, Pepper +239,342)
                                                    ^^^^^^^ +11.4% on Ash

Optimization (single change, validated via parameter sweep 6×6):
    Widen Ash make quotes by 1 tick on each side (bid -1, ask +1).

Why: after the Frankfurt "step-inside-wall" logic picks a price, we back off
by 1 tick. This sacrifices some fill frequency for 1 extra tick of edge
per fill — net positive because the remaining fills still come in,
just at better prices.

Everything else matches trader.py exactly:
  - wall_mid as FV (falls back to 10,000)
  - Same TAKE logic (sweeps asks ≤ fv-1, bids ≥ fv+1, with close-out at FV)
  - Same defensive bid for Pepper when at limit
  - Pepper strategy untouched (already ~80k/day, near theoretical max)
"""

import json
from typing import Dict, List, Optional, Tuple
from datamodel import TradingState, OrderDepth, Order


# ─── Logger ───────────────────────────────────────────────────────────────────

class Logger:
    def __init__(self) -> None:
        self.logs = ""
        self.max_log_length = 3_750

    def print(self, *objects, sep=" ", end="\n") -> None:
        self.logs += sep.join(map(str, objects)) + end

    def flush(self, state, orders, conversions, trader_data) -> None:
        output = json.dumps(
            [
                self.compress_state(state, trader_data),
                self.compress_orders(orders),
                conversions,
                trader_data,
                self.logs,
            ],
            separators=(",", ":"),
        )
        if len(output) > self.max_log_length:
            base_len = len(output) - len(self.logs) - 2
            allowed_logs = max(0, self.max_log_length - base_len)
            self.logs = self.logs[:allowed_logs]
            output = json.dumps(
                [
                    self.compress_state(state, trader_data),
                    self.compress_orders(orders),
                    conversions,
                    trader_data,
                    self.logs,
                ],
                separators=(",", ":"),
            )
        print(output)
        self.logs = ""

    def compress_state(self, state, trader_data):
        return [
            state.timestamp,
            state.traderData,
            [[s, l.product, l.denomination] for s, l in state.listings.items()],
            {s: [d.buy_orders, d.sell_orders] for s, d in state.order_depths.items()},
            {s: [[t.price, t.quantity, t.buyer, t.seller] for t in ts]
                 for s, ts in state.own_trades.items()},
            {s: [[t.price, t.quantity, t.buyer, t.seller] for t in ts]
                 for s, ts in state.market_trades.items()},
            state.position,
            self.compress_observations(state.observations),
        ]

    def compress_observations(self, observations):
        conv = {}
        for product, obs in observations.conversionObservations.items():
            conv[product] = [obs.bidPrice, obs.askPrice, obs.transportFees,
                             obs.exportTariff, obs.importTariff,
                             obs.sugarPrice, obs.sunlightIndex]
        return [observations.plainValueObservations, conv]

    def compress_orders(self, orders):
        return {s: [[o.price, o.quantity] for o in ol] for s, ol in orders.items()}


logger = Logger()


# ─── Constants ────────────────────────────────────────────────────────────────

ASH_COATED_OSMIUM    = "ASH_COATED_OSMIUM"
INTARIAN_PEPPER_ROOT = "INTARIAN_PEPPER_ROOT"
POSITION_LIMIT       = 80


# ─── Shared helpers ───────────────────────────────────────────────────────────

def wall_mid(depth: OrderDepth) -> Optional[float]:
    """Mid of the outermost bid/ask (the MM 'walls'). Stable."""
    if not depth.buy_orders or not depth.sell_orders:
        return None
    return (min(depth.buy_orders.keys()) + max(depth.sell_orders.keys())) / 2


# ─── AshCoatedOsmiumStrategy ─────────────────────────────────────────────────

class AshCoatedOsmiumStrategy:
    """Fixed-FV market maker. Wall-mid FV, Frankfurt overbid/underbid logic
    widened by 1 tick per side vs vanilla Frankfurt (validated optimum)."""

    FALLBACK_FV   = 10_000
    BASE_SIZE     = 15
    WIDEN_TICKS   = 1   # widen make quotes by this many ticks on each side

    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        depth = state.order_depths.get(ASH_COATED_OSMIUM)
        if depth is None or not depth.buy_orders or not depth.sell_orders:
            return {}

        pos    = state.position.get(ASH_COATED_OSMIUM, 0)
        orders: List[Order] = []

        wm = wall_mid(depth)
        fv = wm if wm is not None else self.FALLBACK_FV

        bid_wall = min(depth.buy_orders.keys())
        ask_wall = max(depth.sell_orders.keys())
        max_buy  = POSITION_LIMIT - pos
        max_sell = POSITION_LIMIT + pos

        # ── TAKE ── sweep all levels below FV (buy) / above FV (sell)
        for ask_px in sorted(depth.sell_orders.keys()):
            if ask_px > fv - 1 and not (ask_px <= fv and pos < 0):
                break
            if max_buy <= 0:
                break
            vol = abs(depth.sell_orders[ask_px])
            if ask_px <= fv and pos < 0:
                vol = min(vol, abs(pos))
            qty = min(vol, max_buy)
            if qty > 0:
                orders.append(Order(ASH_COATED_OSMIUM, ask_px, qty))
                max_buy -= qty

        for bid_px in sorted(depth.buy_orders.keys(), reverse=True):
            if bid_px < fv + 1 and not (bid_px >= fv and pos > 0):
                break
            if max_sell <= 0:
                break
            vol = depth.buy_orders[bid_px]
            if bid_px >= fv and pos > 0:
                vol = min(vol, pos)
            qty = min(vol, max_sell)
            if qty > 0:
                orders.append(Order(ASH_COATED_OSMIUM, bid_px, -qty))
                max_sell -= qty

        # ── MAKE ── Frankfurt overbid/underbid with volume check
        bid_price = int(bid_wall + 1)
        ask_price = int(ask_wall - 1)

        for bp in sorted(depth.buy_orders.keys(), reverse=True):
            bv = depth.buy_orders[bp]
            if bp >= fv:
                continue
            if bv > 1 and bp + 1 < fv:
                bid_price = max(bid_price, bp + 1)
                break
            elif bp < fv:
                bid_price = max(bid_price, bp)
                break

        for sp in sorted(depth.sell_orders.keys()):
            sv = abs(depth.sell_orders[sp])
            if sp <= fv:
                continue
            if sv > 1 and sp - 1 > fv:
                ask_price = min(ask_price, sp - 1)
                break
            elif sp > fv:
                ask_price = min(ask_price, sp)
                break

        # ── OPTIMIZATION: widen by WIDEN_TICKS per side ───────────────────────
        bid_price -= self.WIDEN_TICKS
        ask_price += self.WIDEN_TICKS

        # Safety: never cross own book
        if bid_price >= ask_price:
            bid_price = int(fv) - 1
            ask_price = int(fv) + 1

        buy_qty  = min(self.BASE_SIZE, max_buy)
        sell_qty = min(self.BASE_SIZE, max_sell)

        if buy_qty > 0:
            orders.append(Order(ASH_COATED_OSMIUM, bid_price, buy_qty))
        if sell_qty > 0:
            orders.append(Order(ASH_COATED_OSMIUM, ask_price, -sell_qty))

        return {ASH_COATED_OSMIUM: orders}


# ─── IntarianPepperRootStrategy (unchanged — already near-optimal) ───────────

class IntarianPepperRootStrategy:
    """Pure trend-riding long. Known drift: +1000 XIRECs/day.
    Holding max long (80) all day ≈ 80k/day — near theoretical max."""

    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        depth = state.order_depths.get(INTARIAN_PEPPER_ROOT)
        if depth is None or not depth.sell_orders:
            return {}

        pos     = state.position.get(INTARIAN_PEPPER_ROOT, 0)
        max_buy = POSITION_LIMIT - pos
        orders: List[Order] = []

        if max_buy <= 0:
            if depth.buy_orders:
                best_bid = max(depth.buy_orders.keys())
                orders.append(Order(INTARIAN_PEPPER_ROOT, best_bid - 1, 1))
            return {INTARIAN_PEPPER_ROOT: orders}

        remaining = max_buy
        for ask_px in sorted(depth.sell_orders.keys()):
            if remaining <= 0:
                break
            ask_vol = abs(depth.sell_orders[ask_px])
            qty = min(ask_vol, remaining)
            if qty > 0:
                orders.append(Order(INTARIAN_PEPPER_ROOT, ask_px, qty))
                remaining -= qty

        if remaining > 0 and depth.buy_orders:
            best_bid = max(depth.buy_orders.keys())
            orders.append(Order(INTARIAN_PEPPER_ROOT, best_bid + 1, remaining))

        return {INTARIAN_PEPPER_ROOT: orders}


# ─── Trader ───────────────────────────────────────────────────────────────────

class Trader:
    def __init__(self) -> None:
        self.ash    = AshCoatedOsmiumStrategy()
        self.pepper = IntarianPepperRootStrategy()

    def run(self, state: TradingState) -> Tuple[Dict[str, List[Order]], int, str]:
        result: Dict[str, List[Order]] = {}
        result.update(self.ash.run(state))
        result.update(self.pepper.run(state))

        conversions = 0
        trader_data = ""

        logger.flush(state, result, conversions, trader_data)
        return result, conversions, trader_data
