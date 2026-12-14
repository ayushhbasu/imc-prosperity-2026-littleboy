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

ASH_COATED_OSMIUM    = "ASH_COATED_OSMIUM"
INTARIAN_PEPPER_ROOT = "INTARIAN_PEPPER_ROOT"
POSITION_LIMIT       = 80


# ─── Shared helpers ───────────────────────────────────────────────────────────

def wall_mid(depth: OrderDepth) -> Optional[float]:
    """Mid of the deepest (highest-volume) bid and ask levels.
    Frankfurt Hedgehogs technique — more stable than best B/A mid."""
    if not depth.buy_orders or not depth.sell_orders:
        return None
    bid_wall = min(depth.buy_orders.keys())
    ask_wall = max(depth.sell_orders.keys())
    return (bid_wall + ask_wall) / 2


def mm_filtered_mid(depth: OrderDepth, min_vol: int = 15) -> Optional[float]:
    """Mid of only the large-volume (market maker) levels.
    Linear Utility technique — filters noise orders."""
    filtered_bids = [p for p, v in depth.buy_orders.items() if abs(v) >= min_vol]
    filtered_asks = [p for p, v in depth.sell_orders.items() if abs(v) >= min_vol]
    if not filtered_bids or not filtered_asks:
        return None
    return (max(filtered_bids) + min(filtered_asks)) / 2


def microprice(depth: OrderDepth) -> Optional[float]:
    if not depth.buy_orders or not depth.sell_orders:
        return None
    bb = max(depth.buy_orders.keys())
    ba = min(depth.sell_orders.keys())
    bv = abs(depth.buy_orders[bb])
    av = abs(depth.sell_orders[ba])
    total = bv + av
    if total == 0:
        return (bb + ba) / 2.0
    return (bb * av + ba * bv) / total


# ─── AshCoatedOsmiumStrategy (Frankfurt Hedgehogs style) ─────────────────────

class AshCoatedOsmiumStrategy:
    """Fixed FV market maker. Wall-mid FV, Frankfurt overbid/underbid logic.
    No inventory skew — FV is fixed at 10,000 so inventory risk is zero.
    Ported directly from v13-s1 EmeraldsStrategy."""

    FALLBACK_FV = 10_000
    BASE_SIZE   = 15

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

        buy_qty  = min(self.BASE_SIZE, max_buy)
        sell_qty = min(self.BASE_SIZE, max_sell)

        if buy_qty > 0:
            orders.append(Order(ASH_COATED_OSMIUM, bid_price, buy_qty))
        if sell_qty > 0:
            orders.append(Order(ASH_COATED_OSMIUM, ask_price, -sell_qty))

        return {ASH_COATED_OSMIUM: orders}


# ─── IntarianPepperRootStrategy (Pure Trend Long) ────────────────────────────

class IntarianPepperRootStrategy:
    """Pure trend-riding strategy — v7.
    DATA INSIGHT: price = base + 0.001*tick, rising +1000 XIRECs/day.
    Holding POSITION_LIMIT long all day = ~80,000 XIRECs/day.
    Entry cost of buying at ask is ~700 XIRECs — completely irrelevant.

    Logic:
    - If pos < LIMIT: market-take ALL ask levels until full (fills in ~3 ticks)
    - If pos == LIMIT: post a single defensive bid to stay topped up
    - NEVER sell under any circumstances
    """

    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        depth = state.order_depths.get(INTARIAN_PEPPER_ROOT)
        if depth is None or not depth.sell_orders:
            return {}

        pos     = state.position.get(INTARIAN_PEPPER_ROOT, 0)
        max_buy = POSITION_LIMIT - pos
        orders: List[Order] = []

        if max_buy <= 0:
            # Already at limit — post defensive bid to re-fill any knocked-off pos
            if depth.buy_orders:
                best_bid = max(depth.buy_orders.keys())
                orders.append(Order(INTARIAN_PEPPER_ROOT, best_bid - 1, 1))
            return {INTARIAN_PEPPER_ROOT: orders}

        # Not at limit — sweep ALL ask levels immediately
        # Every tick not at limit = lost trend profit
        remaining = max_buy
        for ask_px in sorted(depth.sell_orders.keys()):
            if remaining <= 0:
                break
            ask_vol = abs(depth.sell_orders[ask_px])
            qty = min(ask_vol, remaining)
            if qty > 0:
                orders.append(Order(INTARIAN_PEPPER_ROOT, ask_px, qty))
                remaining -= qty

        # If asks didn't fully fill, post aggressive bid for the rest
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
