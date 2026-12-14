import json
from typing import Dict, List, Optional, Tuple
from datamodel import TradingState, OrderDepth, Order
import numpy as np
# Logger (your exact version - unchanged)
class Logger:
    def __init__(self) -> None:
        self.logs = ""
        self.max_log_length = 3_750

    def print(self, *objects, sep=" ", end="\n") -> None:
        self.logs += sep.join(map(str, objects)) + end

    def flush(self, state: TradingState, orders: Dict[str, List[Order]], conversions: int, trader_data: str) -> None:
        output = json.dumps([
            self.compress_state(state, trader_data),
            self.compress_orders(orders),
            conversions,
            trader_data,
            self.logs,
        ], separators=(",", ":"))
        if len(output) > self.max_log_length:
            base_len = len(output) - len(self.logs) - 2
            allowed_logs = max(0, self.max_log_length - base_len)
            self.logs = self.logs[:allowed_logs]
            output = json.dumps([
                self.compress_state(state, trader_data),
                self.compress_orders(orders),
                conversions,
                trader_data,
                self.logs,
            ], separators=(",", ":"))
        print(output)
        self.logs = ""

    def compress_state(self, state: TradingState, trader_data: str) -> List:
        return [state.timestamp, state.traderData, self.compress_listings(state.listings),
                self.compress_order_depths(state.order_depths),
                self.compress_own_trades(state.own_trades),
                self.compress_market_trades(state.market_trades),
                state.position, self.compress_observations(state.observations)]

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

ASH_COATED_OSMIUM = "ASH_COATED_OSMIUM"
INTARIAN_PEPPER_ROOT = "INTARIAN_PEPPER_ROOT"
POSITION_LIMIT = 80


def wall_mid(depth: OrderDepth) -> Optional[float]:
    if not depth.buy_orders or not depth.sell_orders: return None
    return (min(depth.buy_orders.keys()) + max(depth.sell_orders.keys())) / 2

def mm_filtered_mid(depth: OrderDepth, min_vol: int = 15) -> Optional[float]:
    fb = [p for p, v in depth.buy_orders.items() if abs(v) >= min_vol]
    fa = [p for p, v in depth.sell_orders.items() if abs(v) >= min_vol]
    if not fb or not fa: return None
    return (max(fb) + min(fa)) / 2

def microprice(depth: OrderDepth) -> Optional[float]:
    if not depth.buy_orders or not depth.sell_orders: return None
    bb = max(depth.buy_orders.keys())
    ba = min(depth.sell_orders.keys())
    bv = abs(depth.buy_orders[bb])
    av = abs(depth.sell_orders[ba])
    total = bv + av
    return (bb * av + ba * bv) / total if total > 0 else (bb + ba) / 2.0


# ASH - Frankfurt + light skew
class AshCoatedOsmiumStrategy:
    FALLBACK_FV = 10_000
    BASE_SIZE = 20

    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        depth = state.order_depths.get(ASH_COATED_OSMIUM)
        if depth is None or not depth.buy_orders or not depth.sell_orders:
            return {}

        pos = state.position.get(ASH_COATED_OSMIUM, 0)
        orders: List[Order] = []

        wm = wall_mid(depth)
        fv = wm if wm is not None else self.FALLBACK_FV
        fv += 0.6 * pos / POSITION_LIMIT   # inventory skew

        bid_wall = min(depth.buy_orders.keys())
        ask_wall = max(depth.sell_orders.keys())
        max_buy = POSITION_LIMIT - pos
        max_sell = POSITION_LIMIT + pos

        # TAKE
        for ask_px in sorted(depth.sell_orders.keys()):
            if ask_px > fv - 1 and not (ask_px <= fv and pos < 0): break
            vol = abs(depth.sell_orders[ask_px])
            if ask_px <= fv and pos < 0: vol = min(vol, abs(pos))
            qty = min(vol, max_buy)
            if qty > 0:
                orders.append(Order(ASH_COATED_OSMIUM, ask_px, qty))
                max_buy -= qty

        for bid_px in sorted(depth.buy_orders.keys(), reverse=True):
            if bid_px < fv + 1 and not (bid_px >= fv and pos > 0): break
            vol = depth.buy_orders[bid_px]
            if bid_px >= fv and pos > 0: vol = min(vol, pos)
            qty = min(vol, max_sell)
            if qty > 0:
                orders.append(Order(ASH_COATED_OSMIUM, bid_px, -qty))
                max_sell -= qty

        # MAKE Frankfurt
        bid_price = int(bid_wall + 1)
        ask_price = int(ask_wall - 1)

        for bp in sorted(depth.buy_orders.keys(), reverse=True):
            if bp >= fv: continue
            if depth.buy_orders[bp] > 1 and bp + 1 < fv:
                bid_price = max(bid_price, bp + 1)
                break
            elif bp < fv:
                bid_price = max(bid_price, bp)
                break

        for sp in sorted(depth.sell_orders.keys()):
            if sp <= fv: continue
            if abs(depth.sell_orders[sp]) > 1 and sp - 1 > fv:
                ask_price = min(ask_price, sp - 1)
                break
            elif sp > fv:
                ask_price = min(ask_price, sp)
                break

        if min(self.BASE_SIZE, max_buy) > 0:
            orders.append(Order(ASH_COATED_OSMIUM, bid_price, min(self.BASE_SIZE, max_buy)))
        if min(self.BASE_SIZE, max_sell) > 0:
            orders.append(Order(ASH_COATED_OSMIUM, ask_price, -min(self.BASE_SIZE, max_sell)))

        return {ASH_COATED_OSMIUM: orders}


# PEPPER - Tuned Kalman + explicit drift
class IntarianPepperRootStrategy:
    TAKE_WIDTH = 0
    CLEAR_WIDTH = 0
    ADVERSE_VOLUME = 15
    DISREGARD_EDGE = 1
    JOIN_EDGE = 3
    DEFAULT_EDGE = 2
    BASE_SIZE = 20

    KF_Q = 1.25
    KF_R_NARROW = 0.3
    KF_R_WIDE = 9.0

    def __init__(self) -> None:
        self.kf_x: Optional[float] = None
        self.kf_P: float = 4.0
        self.price_history: List[float] = []   # rolling window for slope

    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        depth = state.order_depths.get(INTARIAN_PEPPER_ROOT)
        if depth is None or not depth.buy_orders or not depth.sell_orders:
            return {}

        pos = state.position.get(INTARIAN_PEPPER_ROOT, 0)

        raw = mm_filtered_mid(depth, self.ADVERSE_VOLUME) or microprice(depth)
        if raw is None:
            return {}

        self.price_history.append(raw)
        if len(self.price_history) > 60:
            self.price_history.pop(0)

        # Trend detection: slope over last 40 ticks
        slope = 0.0
        if len(self.price_history) >= 40:
            recent = np.array(self.price_history[-40:])
            slope = np.polyfit(range(len(recent)), recent, 1)[0]   # linear slope

        best_bid = max(depth.buy_orders.keys())
        best_ask = min(depth.sell_orders.keys())
        spread = best_ask - best_bid

        # Kalman update
        if self.kf_x is None:
            self.kf_x = raw
        else:
            R = self.KF_R_NARROW if spread < 10 else self.KF_R_WIDE
            self.kf_P += self.KF_Q
            K = self.kf_P / (self.kf_P + R)
            self.kf_x += K * (raw - self.kf_x)
            self.kf_P *= (1 - K)

        fv = self.kf_x

        # === Continuous adaptive drift based on slope ===
        if slope > 8:          # strong uptrend → buy more aggressively
            drift_bias = 4.0
        elif slope < -8:       # strong downtrend → sell aggressively
            drift_bias = -4.0
        elif slope > 2:        # mild up
            drift_bias = 2.0
        elif slope < -2:       # mild down
            drift_bias = -2.0
        else:                  # flat → neutral
            drift_bias = 0.0

        # Inventory skew (always active)
        inventory_skew = 1.3 * pos / POSITION_LIMIT
        fv += drift_bias + inventory_skew

        # Rest of TAKE / CLEAR / MAKE (same as before)
        orders: List[Order] = []
        max_buy = POSITION_LIMIT - pos
        max_sell = POSITION_LIMIT + pos
        buy_vol = sell_vol = 0

        for ask_px in sorted(depth.sell_orders.keys()):
            if ask_px > fv - self.TAKE_WIDTH: break
            ask_amt = abs(depth.sell_orders[ask_px])
            if ask_amt > self.ADVERSE_VOLUME: continue
            qty = min(ask_amt, max_buy - buy_vol)
            if qty > 0:
                orders.append(Order(INTARIAN_PEPPER_ROOT, ask_px, qty))
                buy_vol += qty

        for bid_px in sorted(depth.buy_orders.keys(), reverse=True):
            if bid_px < fv + self.TAKE_WIDTH: break
            bid_amt = depth.buy_orders[bid_px]
            if bid_amt > self.ADVERSE_VOLUME: continue
            qty = min(bid_amt, max_sell - sell_vol)
            if qty > 0:
                orders.append(Order(INTARIAN_PEPPER_ROOT, bid_px, -qty))
                sell_vol += qty

        pos_after = pos + buy_vol - sell_vol
        fv_bid = round(fv - self.CLEAR_WIDTH)
        fv_ask = round(fv + self.CLEAR_WIDTH)

        if pos_after > 0:
            clear_qty = sum(v for p, v in depth.buy_orders.items() if p >= fv_ask)
            sent = min(max_sell - sell_vol, clear_qty, pos_after)
            if sent > 0:
                orders.append(Order(INTARIAN_PEPPER_ROOT, fv_ask, -sent))
                sell_vol += sent
        elif pos_after < 0:
            clear_qty = sum(abs(v) for p, v in depth.sell_orders.items() if p <= fv_bid)
            sent = min(max_buy - buy_vol, clear_qty, abs(pos_after))
            if sent > 0:
                orders.append(Order(INTARIAN_PEPPER_ROOT, fv_bid, sent))
                buy_vol += sent

        edge = 2 if spread < 10 else self.DEFAULT_EDGE
        asks_above = [p for p in depth.sell_orders if p > fv + self.DISREGARD_EDGE]
        bids_below = [p for p in depth.buy_orders if p < fv - self.DISREGARD_EDGE]

        ask = round(fv + edge)
        if asks_above:
            best_above = min(asks_above)
            ask = best_above if abs(best_above - fv) <= self.JOIN_EDGE else best_above - 1

        bid = round(fv - edge)
        if bids_below:
            best_below = max(bids_below)
            bid = best_below if abs(fv - best_below) <= self.JOIN_EDGE else best_below + 1

        buy_qty = min(self.BASE_SIZE, max_buy - buy_vol)
        sell_qty = min(self.BASE_SIZE, max_sell - sell_vol)

        if buy_qty > 0: orders.append(Order(INTARIAN_PEPPER_ROOT, bid, buy_qty))
        if sell_qty > 0: orders.append(Order(INTARIAN_PEPPER_ROOT, ask, -sell_qty))

        return {INTARIAN_PEPPER_ROOT: orders}

class Trader:
    def __init__(self) -> None:
        self.ash = AshCoatedOsmiumStrategy()
        self.pepper = IntarianPepperRootStrategy()

    def run(self, state: TradingState) -> Tuple[Dict[str, List[Order]], int, str]:
        if state.traderData and state.timestamp > 0:
            try:
                saved = json.loads(state.traderData)
                if "pep_kf_x" in saved: self.pepper.kf_x = saved["pep_kf_x"]
                if "pep_kf_P" in saved: self.pepper.kf_P = saved["pep_kf_P"]
            except:
                pass

        result: Dict[str, List[Order]] = {}
        result.update(self.ash.run(state))
        result.update(self.pepper.run(state))

        conversions = 0
        trader_data = json.dumps({"pep_kf_x": self.pepper.kf_x, "pep_kf_P": self.pepper.kf_P})

        logger.flush(state, result, conversions, trader_data)
        return result, conversions, trader_data
