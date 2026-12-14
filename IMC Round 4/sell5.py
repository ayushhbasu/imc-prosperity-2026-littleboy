"""
IMC Prosperity Round 4 - AGGRESSIVE TRADING VERSION
Simplified strategy that WILL execute trades
"""

# ============================================
# MOCK CLASSES
# ============================================
try:
    from datamodel import OrderDepth, TradingState, Order, Trade
except ImportError:
    class OrderDepth:
        def __init__(self):
            self.buy_orders = {}
            self.sell_orders = {}
    
    class Order:
        def __init__(self, product: str, price: float, quantity: int):
            self.product = product
            self.price = price
            self.quantity = quantity
    
    class Trade:
        def __init__(self, symbol: str, price: float, quantity: int, buyer: str, seller: str, timestamp: int):
            self.symbol = symbol
            self.price = price
            self.quantity = quantity
            self.buyer = buyer
            self.seller = seller
            self.timestamp = timestamp
    
    class TradingState:
        def __init__(self, timestamp: int, listings: dict, order_depths: dict,
                     own_trades: dict, market_trades: dict, position: dict, observations=None):
            self.timestamp = timestamp
            self.listings = listings
            self.order_depths = order_depths
            self.own_trades = own_trades
            self.market_trades = market_trades
            self.position = position
            self.observations = observations
            self.traderData = ""


# ============================================
# IMPORTS
# ============================================
import json
import numpy as np
import math
from statistics import NormalDist
from collections import defaultdict
import pandas as pd
import os

_N = NormalDist()

# ============================================
# CONSTANTS - AGGRESSIVE FOR TRADING
# ============================================
HYDROGEL_SYMBOL = 'HYDROGEL_PACK'
UNDERLYING_SYMBOL = 'VELVETFRUIT_EXTRACT'

OPTION_SYMBOLS = [
    'VEV_4000', 'VEV_4500', 'VEV_5000', 'VEV_5100', 'VEV_5200',
    'VEV_5300', 'VEV_5400', 'VEV_5500', 'VEV_6000', 'VEV_6500'
]

POS_LIMITS = {
    HYDROGEL_SYMBOL: 200,
    UNDERLYING_SYMBOL: 200,
    **{os: 300 for os in OPTION_SYMBOLS},
}

CONVERSION_LIMIT = 10
MAX_TRADE_SIZE = 20
MAX_POSITION = 100

DAY = 4
DAYS_PER_YEAR = 252

# SIMPLE VOLATILITY ESTIMATE
VOL_SMILE_COEFFS = [0.1336, 0.0192, 0.2259]

# AGGRESSIVE LOW THRESHOLDS
MEAN_REVERSION_THRESHOLD = 1  # Very low - trade on small deviations
TAKER_BOT_OFFSET = 0.5


# ============================================
# SIMPLE PRODUCT TRADER
# ============================================
class SimpleProductTrader:
    def __init__(self, name, state):
        self.name = name
        self.state = state
        self.orders = []
        self.position_limit = POS_LIMITS.get(name, MAX_POSITION)
        self.current_position = state.position.get(name, 0)
        
        # Get order book
        od = state.order_depths.get(name)
        if od:
            self.best_bid = max(od.buy_orders.keys()) if od.buy_orders else None
            self.best_ask = min(od.sell_orders.keys()) if od.sell_orders else None
            self.bid_vol = od.buy_orders.get(self.best_bid, 0) if self.best_bid else 0
            self.ask_vol = -od.sell_orders.get(self.best_ask, 0) if self.best_ask else 0
        else:
            self.best_bid = None
            self.best_ask = None
            self.bid_vol = 0
            self.ask_vol = 0
    
    def buy(self, price, volume):
        vol = min(volume, self.position_limit - self.current_position, self.ask_vol, MAX_TRADE_SIZE)
        if vol > 0 and price > 0:
            self.orders.append(Order(self.name, int(price), vol))
            self.current_position += vol
    
    def sell(self, price, volume):
        vol = min(volume, self.position_limit + self.current_position, self.bid_vol, MAX_TRADE_SIZE)
        if vol > 0 and price > 0:
            self.orders.append(Order(self.name, int(price), -vol))
            self.current_position -= vol
    
    def get_mid(self):
        if self.best_bid and self.best_ask:
            return (self.best_bid + self.best_ask) / 2
        return None


# ============================================
# MAIN TRADER - AGGRESSIVE
# ============================================
class Trader:
    def run(self, state: TradingState):
        result = {}
        
        # ============================================
        # STRATEGY 1: HYDROGEL ARBITRAGE
        # ============================================
        hydrogel = SimpleProductTrader(HYDROGEL_SYMBOL, state)
        
        # Get conversion observations
        if state.observations and state.observations.conversionObservations:
            conv = state.observations.conversionObservations.get(HYDROGEL_SYMBOL)
            if conv:
                ex_bid = conv.bidPrice
                ex_ask = conv.askPrice
                fees = conv.transportFees + conv.importTariff + conv.exportTariff
                taker_price = int(ex_bid + TAKER_BOT_OFFSET)
                
                # Arbitrage: sell locally if price > external ask
                if hydrogel.best_bid and hydrogel.best_bid > ex_ask + fees + 1:
                    hydrogel.sell(hydrogel.best_bid, CONVERSION_LIMIT)
                
                # Arbitrage: buy locally if price < external bid
                elif hydrogel.best_ask and hydrogel.best_ask < ex_bid - fees - 1:
                    hydrogel.buy(hydrogel.best_ask, CONVERSION_LIMIT)
                
                # Passive quoting at taker price
                elif hydrogel.current_position < POS_LIMITS[HYDROGEL_SYMBOL]:
                    hydrogel.buy(taker_price, CONVERSION_LIMIT)
                elif hydrogel.current_position > -POS_LIMITS[HYDROGEL_SYMBOL]:
                    hydrogel.sell(taker_price, CONVERSION_LIMIT)
        
        if hydrogel.orders:
            result[HYDROGEL_SYMBOL] = hydrogel.orders
        
        # ============================================
        # STRATEGY 2: OPTIONS MEAN REVERSION
        # ============================================
        underlying = SimpleProductTrader(UNDERLYING_SYMBOL, state)
        S = underlying.get_mid()
        
        if S:
            TTE = DAY / DAYS_PER_YEAR
            
            # Calculate option fair values and trade deviations
            for opt_symbol in OPTION_SYMBOLS:
                strike = int(opt_symbol.split('_')[1])
                opt = SimpleProductTrader(opt_symbol, state)
                opt_mid = opt.get_mid()
                
                if opt_mid and opt.best_bid and opt.best_ask:
                    # Simple Black-Scholes approximation
                    moneyness = math.log(strike / S) / math.sqrt(TTE) if TTE > 0 else 0
                    a, b, c = VOL_SMILE_COEFFS
                    iv = max(0.05, min(0.80, a * moneyness * moneyness + b * moneyness + c))
                    
                    # Intrinsic value + time value approximation
                    intrinsic = max(0, S - strike)
                    time_value = S * iv * math.sqrt(TTE) * 0.4
                    fair = intrinsic + time_value
                    
                    # Deviation from fair value
                    deviation = opt_mid - fair
                    
                    # AGGRESSIVE: Trade on ANY deviation > 1
                    if deviation > MEAN_REVERSION_THRESHOLD and opt.current_position > -POS_LIMITS[opt_symbol]:
                        # Option overpriced - SELL
                        opt.sell(opt.best_bid, MAX_TRADE_SIZE)
                    elif deviation < -MEAN_REVERSION_THRESHOLD and opt.current_position < POS_LIMITS[opt_symbol]:
                        # Option underpriced - BUY
                        opt.buy(opt.best_ask, MAX_TRADE_SIZE)
                    
                    if opt.orders:
                        result[opt_symbol] = opt.orders
            
            # ============================================
            # STRATEGY 3: UNDERLYING MEAN REVERSION
            # ============================================
            # Keep simple rolling average
            if not hasattr(self, 'price_history'):
                self.price_history = []
            
            self.price_history.append(S)
            if len(self.price_history) > 20:
                self.price_history.pop(0)
            
            if len(self.price_history) >= 10:
                avg = sum(self.price_history) / len(self.price_history)
                dev = S - avg
                
                if dev > MEAN_REVERSION_THRESHOLD and underlying.current_position > -POS_LIMITS[UNDERLYING_SYMBOL]:
                    # Price above average - SELL
                    underlying.sell(underlying.best_bid, MAX_TRADE_SIZE)
                elif dev < -MEAN_REVERSION_THRESHOLD and underlying.current_position < POS_LIMITS[UNDERLYING_SYMBOL]:
                    # Price below average - BUY
                    underlying.buy(underlying.best_ask, MAX_TRADE_SIZE)
            
            if underlying.orders:
                result[UNDERLYING_SYMBOL] = underlying.orders
        
        return result, 0, ""


# ============================================
# BACKTEST
# ============================================
def run_backtest(day: int):
    print(f"\n{'='*70}")
    print(f"RUNNING BACKTEST - DAY {day}")
    print(f"{'='*70}")
    
    price_file = f"prices_round_4_day_{day}.csv"
    trade_file = f"trades_round_4_day_{day}.csv"
    
    if not os.path.exists(price_file):
        print(f"File not found: {price_file}")
        return None
    
    prices = pd.read_csv(price_file, delimiter=';')
    trades = pd.read_csv(trade_file, delimiter=';') if os.path.exists(trade_file) else pd.DataFrame()
    timestamps = sorted(prices['timestamp'].unique())
    
    cash = 1_000_000
    positions = defaultdict(int)
    trades_log = []
    
    class MockObs:
        def __init__(self):
            self.conversionObservations = {}
            self.plainValueObservations = {}
    
    print(f"Processing {len(timestamps)} timestamps...")
    
    for i, ts in enumerate(timestamps):
        if i % 2000 == 0:
            print(f"  Progress: {i}/{len(timestamps)}", end='\r')
        
        ts_prices = prices[prices['timestamp'] == ts]
        ts_trades = trades[trades['timestamp'] == ts] if len(trades) > 0 else pd.DataFrame()
        
        # Build order depths
        order_depths = {}
        for _, row in ts_prices.iterrows():
            product = row['product']
            od = OrderDepth()
            
            for level in range(1, 4):
                bid_p = row.get(f'bid_price_{level}', 0)
                bid_v = row.get(f'bid_volume_{level}', 0)
                ask_p = row.get(f'ask_price_{level}', 0)
                ask_v = row.get(f'ask_volume_{level}', 0)
                
                if pd.notna(bid_p) and pd.notna(bid_v) and bid_p > 0 and bid_v > 0:
                    od.buy_orders[int(bid_p)] = int(bid_v)
                if pd.notna(ask_p) and pd.notna(ask_v) and ask_p > 0 and ask_v > 0:
                    od.sell_orders[int(ask_p)] = -int(ask_v)
            
            order_depths[product] = od
        
        # Build conversion observations for Hydrogel
        obs = MockObs()
        hydrogel_row = ts_prices[ts_prices['product'] == HYDROGEL_SYMBOL]
        if len(hydrogel_row) > 0:
            h_mid = (hydrogel_row.iloc[0]['bid_price_1'] + hydrogel_row.iloc[0]['ask_price_1']) / 2
            # Mock conversion observations
            class ConvObs:
                def __init__(self, price):
                    self.bidPrice = price - 5
                    self.askPrice = price + 5
                    self.transportFees = 1
                    self.importTariff = 0.5
                    self.exportTariff = 0.5
                    self.sugarPrice = 0
                    self.sunlightIndex = 0
            obs.conversionObservations = {HYDROGEL_SYMBOL: ConvObs(h_mid)}
        
        state = TradingState(ts, {}, order_depths, {}, {}, dict(positions), obs)
        state.traderData = ""
        
        trader = Trader()
        try:
            result, conversions, _ = trader.run(state)
            
            for product, orders in result.items():
                for order in orders:
                    if order.quantity > 0:  # BUY
                        cost = order.price * order.quantity
                        if cost <= cash:
                            cash -= cost
                            positions[product] += order.quantity
                            trades_log.append({
                                'ts': ts, 'product': product, 'side': 'BUY',
                                'price': order.price, 'qty': order.quantity
                            })
                    else:  # SELL
                        vol = -order.quantity
                        if positions.get(product, 0) >= vol:
                            cash += order.price * vol
                            positions[product] -= vol
                            trades_log.append({
                                'ts': ts, 'product': product, 'side': 'SELL',
                                'price': order.price, 'qty': vol
                            })
        except Exception as e:
            if i < 5:
                print(f"  Error at {ts}: {e}")
    
    print()
    
    # Mark to market at expiry
    final_prices = {}
    final_ts_data = prices[prices['timestamp'] == timestamps[-1]]
    for _, row in final_ts_data.iterrows():
        product = row['product']
        bid = row.get('bid_price_1', 0)
        ask = row.get('ask_price_1', 0)
        if pd.notna(bid) and pd.notna(ask) and bid > 0 and ask > 0:
            final_prices[product] = (bid + ask) / 2
    
    position_value = 0
    for product, pos in positions.items():
        if pos != 0 and product in final_prices:
            position_value += pos * final_prices[product]
    
    total_value = cash + position_value
    pnl = total_value - 1_000_000
    
    print(f"\n{'='*70}")
    print(f"RESULTS - DAY {day}")
    print(f"{'='*70}")
    print(f"Final Cash: ${cash:,.2f}")
    print(f"Position Value: ${position_value:,.2f}")
    print(f"Total Portfolio: ${total_value:,.2f}")
    print(f"P&L: ${pnl:,.0f}")
    print(f"Return: {pnl / 1_000_000 * 100:.2f}%")
    print(f"Trades: {len(trades_log)}")
    
    if trades_log:
        pd.DataFrame(trades_log).to_csv(f'backtest_day_{day}.csv', index=False)
    
    return {'day': day, 'pnl': pnl, 'trades': len(trades_log)}


# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    print("=" * 70)
    print("IMC PROSPERITY ROUND 4 - AGGRESSIVE BACKTEST")
    print("=" * 70)
    
    results = []
    for day in [1, 2, 3]:
        result = run_backtest(day)
        if result:
            results.append(result)
    
    if results:
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        total_pnl = sum(r['pnl'] for r in results)
        total_trades = sum(r['trades'] for r in results)
        print(f"\nTotal P&L: ${total_pnl:,.0f}")
        print(f"Total Trades: {total_trades}")
        for r in results:
            print(f"  Day {r['day']}: ${r['pnl']:,.0f} | {r['trades']} trades")