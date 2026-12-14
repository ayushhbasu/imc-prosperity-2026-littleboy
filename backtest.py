"""
backtest.py — IMC Prosperity backtesting engine
Supports Round 2 CSV data (prices + trades).

Usage:
    python backtest.py                          # default: all days, trader.py
    python backtest.py --trader R2_Traders_Apr19_V8\ \(1\).py
    python backtest.py --days -1,0              # specific days
    python backtest.py --plot                   # show PnL chart
    python backtest.py --verbose                # print per-tick fills
"""

import argparse
import csv
import importlib.util
import io
import os
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from typing import Dict, List, Tuple

from datamodel import (
    Listing, Observation, Order, OrderDepth, Trade, TradingState,
)

# ── Config ────────────────────────────────────────────────────────────────────

DATA_DIR = Path("ROUND_2")
ALL_DAYS  = [-1, 0, 1]

POSITION_LIMITS: Dict[str, int] = {
    "ASH_COATED_OSMIUM":    80,
    "INTARIAN_PEPPER_ROOT": 80,
}

# ── Loader helpers ────────────────────────────────────────────────────────────

def load_trader(path: str):
    spec = importlib.util.spec_from_file_location("trader_module", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Trader()


def _read_csv(path: Path) -> List[Dict]:
    with open(path) as f:
        return list(csv.DictReader(f, delimiter=";"))


def load_prices(day: int) -> List[Dict]:
    return _read_csv(DATA_DIR / f"prices_round_2_day_{day}.csv")


def load_trades(day: int) -> List[Dict]:
    return _read_csv(DATA_DIR / f"trades_round_2_day_{day}.csv")


def build_order_depth(row: Dict) -> OrderDepth:
    depth = OrderDepth()
    for i in range(1, 4):
        bp = row.get(f"bid_price_{i}", "").strip()
        bv = row.get(f"bid_volume_{i}", "").strip()
        ap = row.get(f"ask_price_{i}", "").strip()
        av = row.get(f"ask_volume_{i}", "").strip()
        if bp and bv:
            depth.buy_orders[int(float(bp))] = int(float(bv))
        if ap and av:
            # sell_orders: negative volumes per datamodel convention
            depth.sell_orders[int(float(ap))] = -int(float(av))
    return depth


# ── Fill logic ────────────────────────────────────────────────────────────────

def fill_order(
    price: int,
    qty: int,           # positive=buy, negative=sell
    depth: OrderDepth,
    market_trades: List[Trade],
) -> List[Tuple[int, int]]:
    """
    Returns list of (fill_price, fill_qty) pairs.

    Taker fills  : sweep book levels immediately.
    Maker fills  : if a market trade happened at our price or better this tick,
                   assume we were on the other side (up to that volume).
    """
    fills: List[Tuple[int, int]] = []

    if qty > 0:  # ── BUY ──
        remaining = qty

        # Taker: sweep asks ≤ our price
        for ask_px in sorted(depth.sell_orders.keys()):
            if ask_px > price or remaining <= 0:
                break
            available = abs(depth.sell_orders[ask_px])
            take = min(available, remaining)
            fills.append((ask_px, take))
            remaining -= take

        # Maker: market trades at price ≤ our bid
        if remaining > 0:
            for t in market_trades:
                if remaining <= 0:
                    break
                if t.price <= price:
                    take = min(t.quantity, remaining)
                    fills.append((price, take))
                    remaining -= take

    else:          # ── SELL ──
        remaining = abs(qty)

        # Taker: sweep bids ≥ our price
        for bid_px in sorted(depth.buy_orders.keys(), reverse=True):
            if bid_px < price or remaining <= 0:
                break
            available = depth.buy_orders[bid_px]
            take = min(available, remaining)
            fills.append((bid_px, -take))
            remaining -= take

        # Maker: market trades at price ≥ our ask
        if remaining > 0:
            for t in market_trades:
                if remaining <= 0:
                    break
                if t.price >= price:
                    take = min(t.quantity, remaining)
                    fills.append((price, -take))
                    remaining -= take

    return fills


# ── Backtester ────────────────────────────────────────────────────────────────

class Backtester:
    def __init__(
        self,
        trader,
        days: List[int],
        position_limits=None,
        verbose: bool = False,
    ):
        self.trader  = trader
        self.days    = days
        self.limits  = position_limits or POSITION_LIMITS
        self.verbose = verbose

    def run(self):
        positions:   Dict[str, int]   = defaultdict(int)
        cash:        Dict[str, float] = defaultdict(float)  # cumulative cash flow
        own_trades:  Dict[str, List[Trade]] = defaultdict(list)
        trader_data: str = ""

        pnl_history: List[Tuple[int, float, Dict]] = []  # (global_ts, pnl, positions)
        ts_offset = 0

        for day in self.days:
            prices_rows = load_prices(day)
            trades_rows = load_trades(day)

            # Group by timestamp
            ts_prices: Dict[int, List[Dict]] = defaultdict(list)
            for row in prices_rows:
                ts_prices[int(row["timestamp"])].append(row)

            ts_market_trades: Dict[int, List[Trade]] = defaultdict(list)
            for row in trades_rows:
                ts = int(row["timestamp"])
                ts_market_trades[ts].append(Trade(
                    symbol   = row["symbol"],
                    price    = int(float(row["price"])),
                    quantity = int(float(row["quantity"])),
                    buyer    = row.get("buyer") or None,
                    seller   = row.get("seller") or None,
                    timestamp= ts,
                ))

            timestamps = sorted(ts_prices.keys())

            for ts in timestamps:
                global_ts = ts_offset + ts

                # Build per-product order depths and mid prices
                order_depths: Dict[str, OrderDepth] = {}
                listings:     Dict[str, Listing]    = {}
                mid_prices:   Dict[str, float]      = {}

                for row in ts_prices[ts]:
                    product = row["product"]
                    order_depths[product] = build_order_depth(row)
                    listings[product]     = Listing(product, product, "XIRECS")
                    mp = row.get("mid_price", "").strip()
                    if mp:
                        mid_prices[product] = float(mp)

                market_trades_at_ts: Dict[str, List[Trade]] = defaultdict(list)
                for t in ts_market_trades.get(ts, []):
                    market_trades_at_ts[t.symbol].append(t)

                state = TradingState(
                    traderData   = trader_data,
                    timestamp    = global_ts,
                    listings     = listings,
                    order_depths = order_depths,
                    own_trades   = dict(own_trades),
                    market_trades= dict(market_trades_at_ts),
                    position     = dict(positions),
                    observations = Observation(),
                )

                own_trades = defaultdict(list)  # reset for this tick

                # ── Call trader (suppress its stdout logger) ──
                try:
                    with redirect_stdout(io.StringIO()):
                        result, conversions, trader_data = self.trader.run(state)
                except Exception as e:
                    print(f"[ERROR] ts={global_ts}: {e}", file=sys.stderr)
                    result = {}

                # ── Process orders ──
                for symbol, order_list in result.items():
                    depth  = order_depths.get(symbol, OrderDepth())
                    limit  = self.limits.get(symbol, 80)
                    mkt    = market_trades_at_ts.get(symbol, [])

                    for order in order_list:
                        pos = positions[symbol]

                        # Clamp to position limit
                        if order.quantity > 0:
                            qty = min(order.quantity, limit - pos)
                        else:
                            qty = max(order.quantity, -(limit + pos))

                        if qty == 0:
                            continue

                        fills = fill_order(order.price, qty, depth, mkt)

                        for fill_px, fill_qty in fills:
                            positions[symbol] += fill_qty
                            cash[symbol]      -= fill_px * fill_qty
                            own_trades[symbol].append(Trade(
                                symbol   = symbol,
                                price    = fill_px,
                                quantity = abs(fill_qty),
                                buyer    = "SUBMISSION" if fill_qty > 0 else None,
                                seller   = "SUBMISSION" if fill_qty < 0 else None,
                                timestamp= global_ts,
                            ))

                            if self.verbose:
                                side = "BUY" if fill_qty > 0 else "SELL"
                                print(f"  ts={global_ts:7d}  {symbol:25s}  {side} "
                                      f"{abs(fill_qty):3d} @ {fill_px:6d}  "
                                      f"pos={positions[symbol]:4d}")

                # ── Mark-to-market PnL ──
                total_pnl = sum(
                    cash[sym] + positions[sym] * mid_prices.get(sym, 0.0)
                    for sym in set(cash) | set(positions)
                )
                per_product_pnl = {
                    sym: cash[sym] + positions[sym] * mid_prices.get(sym, 0.0)
                    for sym in set(cash) | set(positions)
                }
                pnl_history.append((global_ts, total_pnl, dict(positions), per_product_pnl))

            ts_offset += (max(timestamps) + 100) if timestamps else 0

        return pnl_history, dict(cash), dict(positions)


# ── Report ────────────────────────────────────────────────────────────────────

def print_report(pnl_history, final_cash, final_positions, mid_prices_last):
    if not pnl_history:
        print("No data.")
        return

    print("\n" + "=" * 60)
    print("  BACKTEST RESULTS")
    print("=" * 60)

    # Sample every N ticks for readability
    total = len(pnl_history)
    step  = max(1, total // 20)
    print(f"\n{'Timestamp':>12}  {'PnL':>12}  {'Positions'}")
    print("-" * 60)
    for i in range(0, total, step):
        ts, pnl, pos, _ = pnl_history[i]
        pos_str = "  ".join(f"{k}={v:+d}" for k, v in pos.items() if v != 0)
        print(f"{ts:12d}  {pnl:12.0f}  {pos_str}")

    ts_f, pnl_f, pos_f, pp_f = pnl_history[-1]
    print("-" * 60)
    print(f"{'FINAL':>12}  {pnl_f:12.0f}")
    print()

    print("Per-product breakdown:")
    for sym, ppnl in pp_f.items():
        pos_val = final_positions.get(sym, 0)
        cash_val = final_cash.get(sym, 0.0)
        print(f"  {sym:30s}  cash={cash_val:+10.0f}  pos={pos_val:+4d}  total={ppnl:+10.0f}")

    print()
    print(f"Final PnL: {pnl_f:,.0f} XIRECS")
    print("=" * 60)


def plot_pnl(pnl_history):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib not installed. Run: pip install matplotlib")
        return

    timestamps = [h[0] for h in pnl_history]
    total_pnl  = [h[1] for h in pnl_history]

    # Collect per-product
    all_syms = set()
    for h in pnl_history:
        all_syms |= set(h[3].keys())

    fig, axes = plt.subplots(len(all_syms) + 1, 1,
                             figsize=(12, 4 * (len(all_syms) + 1)),
                             sharex=True)
    if len(all_syms) == 0:
        axes = [axes]

    axes[0].plot(timestamps, total_pnl, color="steelblue", linewidth=1.5)
    axes[0].set_title("Total PnL")
    axes[0].set_ylabel("XIRECS")
    axes[0].axhline(0, color="black", linewidth=0.5)
    axes[0].grid(True, alpha=0.3)

    for ax, sym in zip(axes[1:], sorted(all_syms)):
        sym_pnl = [h[3].get(sym, 0.0) for h in pnl_history]
        ax.plot(timestamps, sym_pnl, linewidth=1.2)
        ax.set_title(sym)
        ax.set_ylabel("XIRECS")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Timestamp")
    plt.tight_layout()
    plt.show()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="IMC Prosperity backtester")
    parser.add_argument("--trader", default="trader.py",
                        help="Trader file to backtest (default: trader.py)")
    parser.add_argument("--days", default="-1,0,1",
                        help="Comma-separated list of days (default: -1,0,1)")
    parser.add_argument("--plot", action="store_true",
                        help="Show PnL chart after backtesting")
    parser.add_argument("--verbose", action="store_true",
                        help="Print every fill")
    args = parser.parse_args()

    days = [int(d.strip()) for d in args.days.split(",")]

    print(f"Loading trader: {args.trader}")
    trader = load_trader(args.trader)

    print(f"Running backtest on days: {days}")
    bt = Backtester(trader, days, verbose=args.verbose)
    pnl_history, final_cash, final_positions = bt.run()

    last_mid = {}  # already baked into pnl_history
    print_report(pnl_history, final_cash, final_positions, last_mid)

    if args.plot:
        plot_pnl(pnl_history)


if __name__ == "__main__":
    main()
