from datamodel import TradingState, Order
from typing import List, Dict, Tuple, Optional
import json
import math

PRODUCT = "VELVETFRUIT_EXTRACT"
POSITION_LIMIT = 200
QUOTE_LIMIT = 15
EMA_ALPHA = 0.02
ACTIVE_THR = 2.0

# EXPANDED OPTIONS - Added 5400 and 5500
OPTIONS = {
    "VEV_4000": 300,
    "VEV_4500": 300,
    "VEV_5000": 300,
    "VEV_5100": 300,
    "VEV_5200": 300,
    "VEV_5300": 300,
    "VEV_5400": 300,   # NEW
    "VEV_5500": 300,   # NEW
}
OPT_ALPHA = 0.001
OPT_MARGIN = 1.0
OPT_QUOTE_LIMIT = 15
OPT_TAKE_LIMIT = 10

# NEW: Dynamic position sizing based on signal strength
MAX_POSITION_BY_SIGNAL = {
    0: 100,   # Weak signal
    1: 150,   # Moderate signal
    2: 200,   # Strong signal
    3: 250,   # Very strong signal
}

# NEW: Volatility regime detection
VOL_HIGH_THRESHOLD = 0.35
VOL_LOW_THRESHOLD = 0.15


class Logger:
    def __init__(self):
        self.logs = ""

    def print(self, *objects, sep=" ", end="\n"):
        self.logs += sep.join(map(str, objects)) + end

    def flush(self, state: TradingState, orders: dict, conversions: int, trader_data: str):
        print(json.dumps([
            [state.timestamp, state.traderData, [[l.symbol, l.product, l.denomination] for l in state.listings.values()],
             {s: [od.buy_orders, od.sell_orders] for s, od in state.order_depths.items()},
             [[t.symbol, t.price, t.quantity, t.buyer, t.seller, t.timestamp] for trades in state.own_trades.values() for t in trades],
             [[t.symbol, t.price, t.quantity, t.buyer, t.seller, t.timestamp] for trades in state.market_trades.values() for t in trades],
             dict(state.position), [state.observations.plainValueObservations, {
                 p: [o.bidPrice, o.askPrice, o.transportFees, o.exportTariff, o.importTariff, o.sugarPrice, o.sunlightIndex]
                 for p, o in state.observations.conversionObservations.items()}]],
            [[o.symbol, o.price, o.quantity] for arr in orders.values() for o in arr],
            conversions, trader_data, self.logs], separators=(",", ":")))
        self.logs = ""


logger = Logger()

EMA_WARMUP = 20

# Smile fit (global): sigma(m) = A*m^2 + B*m + C, m = log(K/S)/sqrt(T)
SMILE_A = 0.1336
SMILE_B = 0.0192
SMILE_C = 0.2259


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bsm_delta(S: float, K: float, T: float, sigma: float) -> float:
    if T <= 0 or sigma <= 0 or S <= 0:
        return 1.0 if S > K else 0.0
    d1 = (math.log(S / K) + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
    return norm_cdf(d1)


def smile_sigma(S: float, K: float, T: float) -> float:
    if T <= 0 or S <= 0:
        return SMILE_C
    m = math.log(K / S) / math.sqrt(T)
    return max(0.01, SMILE_A * m * m + SMILE_B * m + SMILE_C)


def update_ema(prev: Optional[float], price: float, alpha: float) -> float:
    return price if prev is None else alpha * price + (1 - alpha) * prev


def pop_mid(depth) -> float:
    best_bid = max(depth.buy_orders, key=lambda p: depth.buy_orders[p])
    best_ask = max(depth.sell_orders, key=lambda p: abs(depth.sell_orders[p]))
    return (best_bid + best_ask) / 2


def estimate_volatility(state: TradingState, S: float) -> float:
    """Estimate current volatility from option prices"""
    ivs = []
    for symbol in OPTIONS:
        depth = state.order_depths.get(symbol)
        if depth and depth.buy_orders and depth.sell_orders:
            mid = (max(depth.buy_orders) + min(depth.sell_orders)) / 2
            if mid > 0:
                K = float(symbol.split("_")[1])
                T = max(0.01, 5 / 365)
                # Quick IV estimate using smile
                iv = smile_sigma(S, K, T)
                ivs.append(iv)
    if ivs:
        return sum(ivs) / len(ivs)
    return 0.20  # Default


def active_orders(depth, fair: float, pos: int, signal_strength: int) -> List[Order]:
    """Enhanced active orders with dynamic sizing"""
    orders = []
    if not depth.sell_orders or not depth.buy_orders:
        return orders
    
    best_ask = min(depth.sell_orders)
    best_bid = max(depth.buy_orders)
    
    # Dynamic position limit based on signal strength
    dynamic_limit = MAX_POSITION_BY_SIGNAL.get(signal_strength, POSITION_LIMIT)
    
    if best_ask < fair - ACTIVE_THR:
        qty = min(QUOTE_LIMIT, dynamic_limit - pos)
        if qty > 0:
            orders.append(Order(PRODUCT, best_ask, qty))
    if best_bid > fair + ACTIVE_THR:
        qty = min(QUOTE_LIMIT, dynamic_limit + pos)
        if qty > 0:
            orders.append(Order(PRODUCT, best_bid, -qty))
    return orders


def passive_orders(depth, fair: float, pos: int, signal_strength: int) -> List[Order]:
    """Enhanced passive orders with dynamic sizing"""
    orders = []
    if not depth.sell_orders or not depth.buy_orders:
        return orders
    
    dynamic_limit = MAX_POSITION_BY_SIGNAL.get(signal_strength, POSITION_LIMIT)
    
    quote_bid = max(depth.buy_orders) + 1
    quote_ask = min(depth.sell_orders) - 1
    
    if quote_bid < fair:
        qty = min(QUOTE_LIMIT, dynamic_limit - pos)
        if qty > 0:
            orders.append(Order(PRODUCT, quote_bid, qty))
    if quote_ask > fair:
        qty = min(QUOTE_LIMIT, dynamic_limit + pos)
        if qty > 0:
            orders.append(Order(PRODUCT, quote_ask, -qty))
    return orders


def option_passive_orders(symbol: str, depth, fair: float, pos: int, limit: int) -> List[Order]:
    orders = []
    if not depth.sell_orders or not depth.buy_orders:
        return orders
    
    quote_bid = max(depth.buy_orders) + 1
    quote_ask = min(depth.sell_orders) - 1
    
    if quote_bid < fair:
        qty = min(OPT_QUOTE_LIMIT, limit - pos)
        if qty > 0:
            orders.append(Order(symbol, quote_bid, qty))
    if quote_ask > fair:
        qty = min(OPT_QUOTE_LIMIT, limit + pos)
        if qty > 0:
            orders.append(Order(symbol, quote_ask, -qty))
    return orders


def option_active_orders(symbol: str, depth, fair: float, pos: int, limit: int) -> List[Order]:
    orders = []
    if not depth.sell_orders or not depth.buy_orders:
        return orders
    
    best_ask = min(depth.sell_orders)
    best_bid = max(depth.buy_orders)
    
    if best_ask < fair - OPT_MARGIN:
        ask_vol = -depth.sell_orders[best_ask] if depth.sell_orders[best_ask] < 0 else depth.sell_orders[best_ask]
        qty = min(limit - pos, ask_vol, OPT_TAKE_LIMIT)
        if qty > 0:
            orders.append(Order(symbol, best_ask, qty))
    if best_bid > fair + OPT_MARGIN:
        bid_vol = depth.buy_orders[best_bid]
        qty = min(limit + pos, bid_vol, OPT_TAKE_LIMIT)
        if qty > 0:
            orders.append(Order(symbol, best_bid, -qty))
    return orders


class Trader:
    def run(self, state: TradingState) -> Tuple[Dict[str, List[Order]], int, str]:
        saved = json.loads(state.traderData) if state.traderData else {}
        result: Dict[str, List[Order]] = {}

        # Options loop: Signal counting
        opt_buy_signals = 0
        opt_sell_signals = 0
        opt_ema = saved.get("opt_ema", {})
        
        # NEW: Track signal quality (not just count)
        opt_buy_conviction = 0.0
        opt_sell_conviction = 0.0
        
        for symbol, limit in OPTIONS.items():
            odepth = state.order_depths.get(symbol)
            if not odepth or not odepth.buy_orders or not odepth.sell_orders:
                continue
            best_bid = max(odepth.buy_orders)
            best_ask = min(odepth.sell_orders)
            mid = (best_bid + best_ask) / 2.0
            fair = update_ema(opt_ema.get(symbol), mid, OPT_ALPHA)
            opt_ema[symbol] = fair
            pos = state.position.get(symbol, 0)

            active = option_active_orders(symbol, odepth, fair, pos, limit)
            passive = option_passive_orders(symbol, odepth, fair, pos, limit)

            # NEW: Track conviction (edge size)
            for o in active:
                if o.quantity > 0:
                    opt_buy_signals += 1
                    edge = (fair - o.price) / fair if fair > 0 else 0
                    opt_buy_conviction += max(0, edge)
                elif o.quantity < 0:
                    opt_sell_signals += 1
                    edge = (o.price - fair) / fair if fair > 0 else 0
                    opt_sell_conviction += max(0, edge)

            orders = active + passive
            if orders:
                result[symbol] = orders
        saved["opt_ema"] = opt_ema

        # NEW: Determine signal strength (0-3)
        signal_strength = 0
        if opt_buy_signals >= 3:
            signal_strength = 3
        elif opt_buy_signals >= 2:
            signal_strength = 2
        elif opt_buy_signals >= 1:
            signal_strength = 1
        
        # NEW: Volatility regime filter
        depth = state.order_depths.get(PRODUCT)
        if depth and depth.buy_orders and depth.sell_orders:
            S = (max(depth.buy_orders) + min(depth.sell_orders)) / 2.0
            current_vol = estimate_volatility(state, S)
            is_high_vol = current_vol > VOL_HIGH_THRESHOLD
            is_low_vol = current_vol < VOL_LOW_THRESHOLD
            
            # Reduce position limits in high vol, increase in low vol
            if is_high_vol:
                effective_limit = POSITION_LIMIT * 0.5
            elif is_low_vol:
                effective_limit = POSITION_LIMIT * 1.5
            else:
                effective_limit = POSITION_LIMIT

        # Spot: EMA MM with signal-based thresholds
        if depth and depth.buy_orders and depth.sell_orders:
            mid = (max(depth.buy_orders) + min(depth.sell_orders)) / 2
            ema = update_ema(saved.get("ema"), mid, EMA_ALPHA)
            pos = state.position.get(PRODUCT, 0)
            best_ask = min(depth.sell_orders)
            best_bid = max(depth.buy_orders)

            # Dynamic thresholds based on signal strength
            if opt_buy_signals >= 2:
                buy_thr = 0.0
                sell_thr = ACTIVE_THR
            elif opt_sell_signals >= 2:
                buy_thr = ACTIVE_THR
                sell_thr = 0.0
            else:
                buy_thr = ACTIVE_THR
                sell_thr = ACTIVE_THR

            # Apply conviction adjustment
            if opt_buy_conviction > 0.05:  # Strong conviction
                buy_thr = max(0, buy_thr - 1.0)
            if opt_sell_conviction > 0.05:
                sell_thr = max(0, sell_thr - 1.0)

            spot_orders = []
            
            # Active orders with dynamic limits
            if best_ask <= ema - buy_thr:
                qty = min(QUOTE_LIMIT, int(effective_limit) - pos)
                if qty > 0:
                    spot_orders.append(Order(PRODUCT, best_ask, qty))
            if best_bid >= ema + sell_thr:
                qty = min(QUOTE_LIMIT, int(effective_limit) + pos)
                if qty > 0:
                    spot_orders.append(Order(PRODUCT, best_bid, -qty))
            
            # Passive orders
            spot_orders += passive_orders(depth, ema, pos, signal_strength)
            result[PRODUCT] = spot_orders
            saved["ema"] = ema

        # Delta instrumentation
        spot_depth = state.order_depths.get(PRODUCT)
        if spot_depth and spot_depth.buy_orders and spot_depth.sell_orders:
            S = (max(spot_depth.buy_orders) + min(spot_depth.sell_orders)) / 2.0
            day = state.timestamp // 1_000_000
            T = max(0.0, (5 - day) / 365.0)
            spot_pos = state.position.get(PRODUCT, 0)
            net_delta = float(spot_pos)
            per_strike = []
            for symbol in OPTIONS:
                K = float(symbol.split("_")[1])
                pos = state.position.get(symbol, 0)
                sigma = smile_sigma(S, K, T)
                d = bsm_delta(S, K, T, sigma)
                net_delta += pos * d
                per_strike.append(f"{symbol}:{pos}:{d:.4f}")
            logger.print(f"DELTA,{state.timestamp},{S:.2f},{spot_pos},{net_delta:.2f}," + ",".join(per_strike))
            
            # NEW: Delta hedge signal
            saved["net_delta"] = net_delta

        trader_data = json.dumps(saved)
        logger.flush(state, result, 0, trader_data)
        return result, 0, trader_data