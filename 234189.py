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

    def flush(
        self,
        state: TradingState,
        orders: Dict[str, List[Order]],
        conversions: int,
        trader_data: str,
    ) -> None:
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

    def compress_state(self, state: TradingState, trader_data: str) -> List:
        return [
            state.timestamp,
            state.traderData,
            self.compress_listings(state.listings),
            self.compress_order_depths(state.order_depths),
            self.compress_own_trades(state.own_trades),
            self.compress_market_trades(state.market_trades),
            state.position,
            self.compress_observations(state.observations),
        ]

    def compress_listings(self, listings: dict) -> List:
        return [[s, l.product, l.denomination] for s, l in listings.items()]

    def compress_order_depths(self, order_depths: Dict[str, OrderDepth]) -> Dict:
        return {s: [d.buy_orders, d.sell_orders] for s, d in order_depths.items()}

    def compress_own_trades(self, own_trades: Dict[str, List]) -> Dict:
        return {s: [[t.price, t.quantity, t.buyer, t.seller] for t in ts] for s, ts in own_trades.items()}

    def compress_market_trades(self, market_trades: Dict[str, List]) -> Dict:
        return {s: [[t.price, t.quantity, t.buyer, t.seller] for t in ts] for s, ts in market_trades.items()}

    def compress_observations(self, observations) -> List:
        conv = {}
        for product, obs in observations.conversionObservations.items():
            conv[product] = [obs.bidPrice, obs.askPrice, obs.transportFees, obs.exportTariff, obs.importTariff, obs.sugarPrice, obs.sunlightIndex]
        return [observations.plainValueObservations, conv]

    def compress_orders(self, orders: Dict[str, List[Order]]) -> Dict:
        return {s: [[o.price, o.quantity] for o in ol] for s, ol in orders.items()}


logger = Logger()


# ─── Constants ────────────────────────────────────────────────────────────────

ASH_COATED_OSMIUM = "ASH_COATED_OSMIUM"
INTARIAN_PEPPER_ROOT = "INTARIAN_PEPPER_ROOT"
POSITION_LIMIT = 80


# ─── Shared helpers ───────────────────────────────────────────────────────────

def wall_mid(depth: OrderDepth) -> Optional[float]:
    """Mid of the deepest (highest-volume) bid and ask levels.
    Frankfurt Hedgehogs technique — more stable than best B/A mid."""
    if not depth.buy_orders or not depth.sell_orders:
        return None
    bid_wall = min(depth.buy_orders.keys())    # deepest bid (lowest price)
    ask_wall = max(depth.sell_orders.keys())   # deepest ask (highest price)
    return (bid_wall + ask_wall) / 2


# ─── AshCoatedOsmiumStrategy (Frankfurt Hedgehogs style) ─────────────────────

class AshCoatedOsmiumStrategy:
    """Fixed FV market maker. Wall-mid FV, Frankfurt overbid/underbid logic.
    Inventory skew is optional and controlled via class-level parameters.
    Ported directly from v13-s1 EmeraldsStrategy."""

    FALLBACK_FV = 10_000
    BASE_SIZE = 26
    TAKE_WIDTH = 2
    CLEAR_WIDTH = 0
    QUOTE_INSIDE_TICKS = 1
    VOLUME_IMPROVE_THRESHOLD = 5
    SKEW_PER_20 = 0

    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        depth = state.order_depths.get(ASH_COATED_OSMIUM)
        if depth is None or not depth.buy_orders or not depth.sell_orders:
            return {}

        pos = state.position.get(ASH_COATED_OSMIUM, 0)
        orders: List[Order] = []

        # FV: wall_mid (Frankfurt), fallback to 10,000
        wm = wall_mid(depth)
        fv = wm if wm is not None else self.FALLBACK_FV

        bid_wall = min(depth.buy_orders.keys())
        ask_wall = max(depth.sell_orders.keys())
        max_buy = POSITION_LIMIT - pos
        max_sell = POSITION_LIMIT + pos
        buy_take_edge = fv - self.TAKE_WIDTH
        sell_take_edge = fv + self.TAKE_WIDTH
        buy_clear_edge = fv + self.CLEAR_WIDTH
        sell_clear_edge = fv - self.CLEAR_WIDTH

        # ── TAKE ── sweep all levels below FV (buy) / above FV (sell)
        # Also clear at FV if inventory is nonzero (Frankfurt technique)
        for ask_px in sorted(depth.sell_orders.keys()):
            if ask_px > buy_take_edge and not (ask_px <= buy_clear_edge and pos < 0):
                break
            if max_buy <= 0:
                break
            vol = abs(depth.sell_orders[ask_px])
            if ask_px <= buy_clear_edge and pos < 0:
                vol = min(vol, abs(pos))
            qty = min(vol, max_buy)
            if qty > 0:
                orders.append(Order(ASH_COATED_OSMIUM, ask_px, qty))
                max_buy -= qty

        for bid_px in sorted(depth.buy_orders.keys(), reverse=True):
            if bid_px < sell_take_edge and not (bid_px >= sell_clear_edge and pos > 0):
                break
            if max_sell <= 0:
                break
            vol = depth.buy_orders[bid_px]
            if bid_px >= sell_clear_edge and pos > 0:
                vol = min(vol, pos)
            qty = min(vol, max_sell)
            if qty > 0:
                orders.append(Order(ASH_COATED_OSMIUM, bid_px, -qty))
                max_sell -= qty

        # ── MAKE ── Frankfurt overbid/underbid with volume check
        bid_price = int(bid_wall + self.QUOTE_INSIDE_TICKS)
        ask_price = int(ask_wall - self.QUOTE_INSIDE_TICKS)

        # Overbid: find best bid below wall_mid with real volume (>1), penny it
        for bp in sorted(depth.buy_orders.keys(), reverse=True):
            bv = depth.buy_orders[bp]
            if bp >= fv:
                continue
            if bv >= self.VOLUME_IMPROVE_THRESHOLD and bp + self.QUOTE_INSIDE_TICKS < fv:
                bid_price = max(bid_price, bp + self.QUOTE_INSIDE_TICKS)
                break
            elif bp < fv:
                bid_price = max(bid_price, bp)
                break

        # Underbid: find best ask above wall_mid with real volume, penny it
        for sp in sorted(depth.sell_orders.keys()):
            sv = abs(depth.sell_orders[sp])
            if sp <= fv:
                continue
            if sv >= self.VOLUME_IMPROVE_THRESHOLD and sp - self.QUOTE_INSIDE_TICKS > fv:
                ask_price = min(ask_price, sp - self.QUOTE_INSIDE_TICKS)
                break
            elif sp > fv:
                ask_price = min(ask_price, sp)
                break

        if self.SKEW_PER_20 > 0:
            skew_ticks = int(round((pos / 20.0) * self.SKEW_PER_20))
            bid_price -= skew_ticks
            ask_price -= skew_ticks

        if bid_price >= ask_price:
            anchor = int(round(fv))
            bid_price = anchor - 1
            ask_price = anchor + 1

        buy_qty = min(self.BASE_SIZE, max_buy)
        sell_qty = min(self.BASE_SIZE, max_sell)

        if buy_qty > 0:
            orders.append(Order(ASH_COATED_OSMIUM, bid_price, buy_qty))
        if sell_qty > 0:
            orders.append(Order(ASH_COATED_OSMIUM, ask_price, -sell_qty))

        return {ASH_COATED_OSMIUM: orders}


# ─── IntarianPepperRootStrategy (pure trend long) ────────────────────────────

class IntarianPepperRootStrategy:
    """Pure trend-long strategy.
    PEPPER drifts +1,000 XIRECs/day. Holding +80 long all day captures ~7,300
    live XIRECs vs ~2,771 from neutral MM.
    Skip WALL-bot asks (≥15 units) to avoid overpaying for adverse-selected
    inventory; only take INNER-bot asks (≤14 units)."""

    ADVERSE_VOLUME = 15   # WALL bot threshold — skip large-volume asks

    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        depth = state.order_depths.get(INTARIAN_PEPPER_ROOT)
        if depth is None or not depth.sell_orders:
            return {}

        pos = state.position.get(INTARIAN_PEPPER_ROOT, 0)
        max_buy = POSITION_LIMIT - pos

        orders: List[Order] = []

        if max_buy <= 0:
            # At limit — post defensive bid 1 below best bid to re-fill any leak
            if depth.buy_orders:
                orders.append(Order(INTARIAN_PEPPER_ROOT, max(depth.buy_orders.keys()) - 1, 1))
            return {INTARIAN_PEPPER_ROOT: orders}

        # Sweep asks that are NOT WALL-bot level (skip large-volume asks)
        remaining = max_buy
        for ask_px in sorted(depth.sell_orders.keys()):
            if remaining <= 0:
                break
            ask_vol = abs(depth.sell_orders[ask_px])
            if ask_vol >= self.ADVERSE_VOLUME:
                continue  # skip WALL bot (large volume = adverse selection)
            qty = min(ask_vol, remaining)
            if qty > 0:
                orders.append(Order(INTARIAN_PEPPER_ROOT, ask_px, qty))
                remaining -= qty

        # Post aggressive bid for any unfilled capacity (ensures we reach +80 quickly)
        if remaining > 0 and depth.buy_orders:
            orders.append(Order(INTARIAN_PEPPER_ROOT, max(depth.buy_orders.keys()) + 1, remaining))

        return {INTARIAN_PEPPER_ROOT: orders}


# ─── Trader ───────────────────────────────────────────────────────────────────

class Trader:
    def __init__(self) -> None:
        self.ash = AshCoatedOsmiumStrategy()
        self.pepper = IntarianPepperRootStrategy()

    def run(self, state: TradingState) -> Tuple[Dict[str, List[Order]], int, str]:
        result: Dict[str, List[Order]] = {}
        result.update(self.ash.run(state))
        result.update(self.pepper.run(state))

        logger.flush(state, result, 0, "")
        return result, 0, ""