"""
Round 4 Trader - Complete Self-Contained Backtest
No external dependencies needed
"""

# ============================================
# MOCK DATAMODULE (Must be FIRST)
# ============================================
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

####### GENERAL ####### GENERAL ####### GENERAL ####### GENERAL ####### GENERAL ####### GENERAL ####### GENERAL ####### GENERAL  

# Round 4 Products
HYDROGEL_SYMBOL = 'HYDROGEL_PACK'
UNDERLYING_SYMBOL = 'VELVETFRUIT_EXTRACT'

# Round 4 Options (10 strikes)
OPTION_SYMBOLS = [
    'VEV_4000', 'VEV_4500', 'VEV_5000', 'VEV_5100', 'VEV_5200',
    'VEV_5300', 'VEV_5400', 'VEV_5500', 'VEV_6000', 'VEV_6500'
]

# Round 4 Position Limits
POS_LIMITS = {
    HYDROGEL_SYMBOL: 200,
    UNDERLYING_SYMBOL: 200,
    **{os: 300 for os in OPTION_SYMBOLS},
}

CONVERSION_LIMIT = 10

LONG, NEUTRAL, SHORT = 1, 0, -1

# Round 4 Counterparty Analysis
INFORMED_TRADER_ID = 'Mark_01'
COUNTERPARTY_HISTORY_WINDOW = 100
SMART_MONEY_THRESHOLD = 0.6

# Round 4 Options Parameters
DAY = 4
DAYS_PER_YEAR = 252

# Volatility Smile Coefficients
VOL_SMILE_COEFFS = [0.1336, 0.0192, 0.2259]

# Trading Thresholds
THR_OPEN, THR_CLOSE = 0.5, 0
LOW_VEGA_THR_ADJ = 0.5
THEO_NORM_WINDOW = 20
IV_SCALPING_THR = 0.7
IV_SCALPING_WINDOW = 100

# Underlying Mean Reversion
underlying_mean_reversion_thr = 15
underlying_mean_reversion_window = 10

# Options Mean Reversion
options_mean_reversion_thr = 5
options_mean_reversion_window = 30

# HYDROGEL Arbitrage Parameters
TAKER_BOT_OFFSET = 0.5
TAKER_BOT_FILL_PROBABILITY = 0.6

BACKTEST_MODE = False
BACKTEST_DATA = None
BACKTEST_INDEX = 0


# ============================================
# PRODUCT TRADER CLASS
# ============================================
class ProductTrader:

    def __init__(self, name, state, prints, new_trader_data, product_group=None):

        self.orders = []

        self.name = name
        self.state = state
        self.prints = prints
        self.new_trader_data = new_trader_data
        self.product_group = name if product_group is None else product_group

        self.last_traderData = self.get_last_traderData()

        self.position_limit = POS_LIMITS.get(self.name, 0)
        self.initial_position = self.state.position.get(self.name, 0)

        self.expected_position = self.initial_position

        self.mkt_buy_orders, self.mkt_sell_orders = self.get_order_depth()
        self.bid_wall, self.wall_mid, self.ask_wall = self.get_walls()
        self.best_bid, self.best_ask = self.get_best_bid_ask()

        self.max_allowed_buy_volume, self.max_allowed_sell_volume = self.get_max_allowed_volume()
        self.total_mkt_buy_volume, self.total_mkt_sell_volume = self.get_total_market_buy_sell_volume()

    def get_last_traderData(self):
        last_traderData = {}
        try:
            if self.state.traderData != '':
                last_traderData = json.loads(self.state.traderData)
        except:
            pass
        return last_traderData

    def get_best_bid_ask(self):
        best_bid = best_ask = None
        try:
            if len(self.mkt_buy_orders) > 0:
                best_bid = max(self.mkt_buy_orders.keys())
            if len(self.mkt_sell_orders) > 0:
                best_ask = min(self.mkt_sell_orders.keys())
        except:
            pass
        return best_bid, best_ask

    def get_walls(self):
        bid_wall = wall_mid = ask_wall = None
        try:
            bid_wall = min([x for x, _ in self.mkt_buy_orders.items()])
        except:
            pass
        try:
            ask_wall = max([x for x, _ in self.mkt_sell_orders.items()])
        except:
            pass
        try:
            wall_mid = (bid_wall + ask_wall) / 2
        except:
            pass
        return bid_wall, wall_mid, ask_wall

    def get_total_market_buy_sell_volume(self):
        market_bid_volume = market_ask_volume = 0
        try:
            market_bid_volume = sum([v for p, v in self.mkt_buy_orders.items()])
            market_ask_volume = sum([v for p, v in self.mkt_sell_orders.items()])
        except:
            pass
        return market_bid_volume, market_ask_volume

    def get_max_allowed_volume(self):
        max_allowed_buy_volume = self.position_limit - self.initial_position
        max_allowed_sell_volume = self.position_limit + self.initial_position
        return max_allowed_buy_volume, max_allowed_sell_volume

    def get_order_depth(self):
        order_depth, buy_orders, sell_orders = {}, {}, {}
        try:
            order_depth = self.state.order_depths[self.name]
        except:
            pass
        try:
            buy_orders = {bp: abs(bv) for bp, bv in sorted(order_depth.buy_orders.items(), key=lambda x: x[0], reverse=True)}
        except:
            pass
        try:
            sell_orders = {sp: abs(sv) for sp, sv in sorted(order_depth.sell_orders.items(), key=lambda x: x[0])}
        except:
            pass
        return buy_orders, sell_orders

    def bid(self, price, volume, logging=True):
        abs_volume = min(abs(int(volume)), self.max_allowed_buy_volume)
        if abs_volume <= 0:
            return
        order = Order(self.name, int(price), abs_volume)
        if logging:
            self.log("BUYO", {"p": price, "s": self.name, "v": int(volume)}, product_group='ORDERS')
        self.max_allowed_buy_volume -= abs_volume
        self.orders.append(order)

    def ask(self, price, volume, logging=True):
        abs_volume = min(abs(int(volume)), self.max_allowed_sell_volume)
        if abs_volume <= 0:
            return
        order = Order(self.name, int(price), -abs_volume)
        if logging:
            self.log("SELLO", {"p": price, "s": self.name, "v": int(volume)}, product_group='ORDERS')
        self.max_allowed_sell_volume -= abs_volume
        self.orders.append(order)

    def log(self, kind, message, product_group=None):
        if product_group is None:
            product_group = self.product_group
        if product_group == 'ORDERS':
            group = self.prints.get(product_group, [])
            group.append({kind: message})
        else:
            group = self.prints.get(product_group, {})
            group[kind] = message
        self.prints[product_group] = group

    def check_for_informed(self):
        informed_direction, informed_bought_ts, informed_sold_ts = NEUTRAL, None, None

        informed_bought_ts, informed_sold_ts = self.last_traderData.get(self.name, [None, None])

        trades = self.state.market_trades.get(self.name, []) + self.state.own_trades.get(self.name, [])

        for trade in trades:
            if trade.buyer == INFORMED_TRADER_ID:
                informed_bought_ts = trade.timestamp
            if trade.seller == INFORMED_TRADER_ID:
                informed_sold_ts = trade.timestamp

        self.new_trader_data[self.name] = [informed_bought_ts, informed_sold_ts]

        informed_sold = informed_sold_ts is not None
        informed_bought = informed_bought_ts is not None

        if not informed_bought and not informed_sold:
            informed_direction = NEUTRAL
        elif not informed_bought and informed_sold:
            informed_direction = SHORT
        elif informed_bought and not informed_sold:
            informed_direction = LONG
        elif informed_bought and informed_sold:
            if informed_sold_ts > informed_bought_ts:
                informed_direction = SHORT
            elif informed_sold_ts < informed_bought_ts:
                informed_direction = LONG
            else:
                informed_direction = NEUTRAL

        self.log('TD', self.new_trader_data[self.name])
        self.log('ID', informed_direction)

        return informed_direction, informed_bought_ts, informed_sold_ts

    def get_orders(self):
        return {}


# ============================================
# OPTION TRADER CLASS
# ============================================
class OptionTrader:
    def __init__(self, state, prints, new_trader_data):
        self.options = [ProductTrader(os, state, prints, new_trader_data, product_group='OPTION') for os in OPTION_SYMBOLS]
        self.underlying = ProductTrader(UNDERLYING_SYMBOL, state, prints, new_trader_data, product_group='OPTION')
        self.hydrogel = ProductTrader(HYDROGEL_SYMBOL, state, prints, new_trader_data, product_group='OPTION')

        self.state = state
        self.last_traderData = self.underlying.last_traderData
        self.new_trader_data = new_trader_data

        self.indicators = self.calculate_indicators()
        self.counterparty_stats = defaultdict(lambda: {"flow": 0, "aggr": 0, "passive": 0, "impact": 0, "streak": 0})

    def get_iv_from_smile(self, K, S, TTE):
        if TTE <= 0 or S <= 0:
            return 0.25
        m = math.log(K / S) / math.sqrt(TTE)
        a, b, c = VOL_SMILE_COEFFS
        iv = a * m * m + b * m + c
        return max(0.05, min(0.80, iv))

    def get_option_values(self, S, K, TTE):
        def bs_call(S, K, TTE, s, r=0):
            if TTE <= 0:
                return max(0, S - K), 1.0 if S > K else 0.0
            d1 = (math.log(S / K) + (r + 0.5 * s ** 2) * TTE) / (s * math.sqrt(TTE))
            d2 = d1 - s * math.sqrt(TTE)
            return S * _N.cdf(d1) - K * math.exp(-r * TTE) * _N.cdf(d2), _N.cdf(d1)

        def bs_vega(S, K, TTE, s, r=0):
            if TTE <= 0:
                return 0.0
            d1 = (math.log(S / K) + (r + 0.5 * s ** 2) * TTE) / (s * math.sqrt(TTE))
            return S * _N.pdf(d1) * math.sqrt(TTE)

        iv = self.get_iv_from_smile(K, S, TTE)
        bs_call_value, delta = bs_call(S, K, TTE, iv)
        vega = bs_vega(S, K, TTE, iv)
        return bs_call_value, delta, vega

    def calculate_ema(self, td_key, window, value):
        old_mean = self.last_traderData.get(td_key, value)
        alpha = 2 / (window + 1)
        new_mean = alpha * value + (1 - alpha) * old_mean
        self.new_trader_data[td_key] = new_mean
        return new_mean

    def update_counterparty_stats(self):
        for product, trades in self.state.market_trades.items():
            for trade in trades:
                trader = trade.buyer or trade.seller
                if trader is None:
                    continue
                stats = self.counterparty_stats[trader]
                signed = trade.quantity if trade.buyer == trader else -trade.quantity
                stats["flow"] += signed
                is_aggr = abs(trade.price - self.underlying.wall_mid) > 0.5 if self.underlying.wall_mid else False
                if is_aggr:
                    stats["aggr"] += signed
                else:
                    stats["passive"] += signed
                stats["impact"] = 0.9 * stats["impact"] + 0.1 * abs(trade.price - (self.underlying.wall_mid or trade.price))
                if signed > 0:
                    stats["streak"] = max(1, stats["streak"] + 1)
                else:
                    stats["streak"] = min(-1, stats["streak"] - 1)

    def get_flow_alpha(self):
        alpha = 0
        for t in self.counterparty_stats.values():
            weight = abs(t["aggr"]) + t["impact"]
            if abs(t["streak"]) > 5:
                alpha += weight * np.sign(t["flow"])
            else:
                alpha -= 0.3 * weight * np.sign(t["flow"])
        return alpha / (len(self.counterparty_stats) + 1)

    def calculate_indicators(self):
        indicators = {
            'ema_u_dev': None,
            'ema_o_dev': None,
            'mean_theo_diffs': {},
            'current_theo_diffs': {},
            'switch_means': {},
            'deltas': {},
            'vegas': {},
        }

        if self.underlying.wall_mid is not None:
            new_mean_price = self.calculate_ema('ema_u', underlying_mean_reversion_window, self.underlying.wall_mid)
            indicators['ema_u_dev'] = self.underlying.wall_mid - new_mean_price

            new_mean_price = self.calculate_ema('ema_o', options_mean_reversion_window, self.underlying.wall_mid)
            indicators['ema_o_dev'] = self.underlying.wall_mid - new_mean_price

            tte = DAY / DAYS_PER_YEAR
            underlying = (self.underlying.best_bid + self.underlying.best_ask) / 2 if self.underlying.best_bid and self.underlying.best_ask else self.underlying.wall_mid

            for option in self.options:
                k = int(option.name.split('_')[-1])

                if option.wall_mid is None:
                    if option.ask_wall is not None:
                        option.wall_mid = option.ask_wall - 0.5
                        option.bid_wall = option.ask_wall - 1
                        option.best_bid = option.ask_wall - 1
                    elif option.bid_wall is not None:
                        option.wall_mid = option.bid_wall + 0.5
                        option.ask_wall = option.bid_wall + 1
                        option.best_ask = option.bid_wall + 1

                if option.wall_mid is not None:
                    option_theo, option_delta, option_vega = self.get_option_values(underlying, k, tte)
                    option_theo_diff = option.wall_mid - option_theo

                    indicators['current_theo_diffs'][option.name] = option_theo_diff
                    indicators['deltas'][option.name] = option_delta
                    indicators['vegas'][option.name] = option_vega

                    new_mean_diff = self.calculate_ema(f'{option.name}_theo_diff', THEO_NORM_WINDOW, option_theo_diff)
                    indicators['mean_theo_diffs'][option.name] = new_mean_diff

                    new_mean_avg_dev = self.calculate_ema(f'{option.name}_avg_devs', IV_SCALPING_WINDOW, abs(option_theo_diff - new_mean_diff))
                    indicators['switch_means'][option.name] = new_mean_avg_dev

        return indicators

    def get_orders(self):
        if self.state.timestamp / 100 < min(THEO_NORM_WINDOW, underlying_mean_reversion_window, options_mean_reversion_window):
            return {}

        self.update_counterparty_stats()
        flow_alpha = self.get_flow_alpha()

        out = {}

        for option in self.options:
            k = int(option.name.split('_')[-1])
            tte = DAY / DAYS_PER_YEAR
            underlying = (self.underlying.best_bid + self.underlying.best_ask) / 2 if self.underlying.best_bid and self.underlying.best_ask else self.underlying.wall_mid

            if option.name in self.indicators['current_theo_diffs'] and self.indicators.get('ema_o_dev') is not None:
                current_deviation = self.indicators['ema_o_dev']
                iv_deviation = self.indicators['current_theo_diffs'][option.name] - self.indicators['mean_theo_diffs'].get(option.name, 0)
                current_deviation += iv_deviation + flow_alpha * 10

                if current_deviation > options_mean_reversion_thr and option.max_allowed_sell_volume > 0:
                    option.ask(option.best_bid, option.max_allowed_sell_volume)
                elif current_deviation < -options_mean_reversion_thr and option.max_allowed_buy_volume > 0:
                    option.bid(option.best_ask, option.max_allowed_buy_volume)

                out[option.name] = option.orders

        if self.indicators.get('ema_u_dev') is not None:
            current_deviation = self.indicators['ema_o_dev'] + flow_alpha * 5
            if current_deviation > underlying_mean_reversion_thr and self.underlying.max_allowed_sell_volume > 0:
                self.underlying.ask(self.underlying.bid_wall + 1, self.underlying.max_allowed_sell_volume)
            elif current_deviation < -underlying_mean_reversion_thr and self.underlying.max_allowed_buy_volume > 0:
                self.underlying.bid(self.underlying.ask_wall - 1, self.underlying.max_allowed_buy_volume)

        out[self.underlying.name] = self.underlying.orders

        return out


# ============================================
# HYDROGEL TRADER
# ============================================
class HydrogelTrader(ProductTrader):
    def __init__(self, state, prints, new_trader_data):
        super().__init__(HYDROGEL_SYMBOL, state, prints, new_trader_data)
        self.conversions = 0

    def get_orders(self):
        conv_obs = self.state.observations.conversionObservations.get(self.name)
        if not conv_obs:
            return {self.name: self.orders}

        ex_raw_bid, ex_raw_ask = conv_obs.bidPrice, conv_obs.askPrice
        transport_fees = conv_obs.transportFees
        export_tariff = conv_obs.exportTariff
        import_tariff = conv_obs.importTariff

        taker_bot_price = int(ex_raw_bid + TAKER_BOT_OFFSET)

        ex_ask = ex_raw_ask + import_tariff + transport_fees
        ex_bid = ex_raw_bid - export_tariff - transport_fees

        if self.best_bid and self.best_bid > ex_ask + 1 and self.max_allowed_sell_volume > 0:
            volume = min(CONVERSION_LIMIT, self.max_allowed_sell_volume)
            self.ask(self.best_bid, volume)

        elif self.best_ask and self.best_ask < ex_bid - 1 and self.max_allowed_buy_volume > 0:
            volume = min(CONVERSION_LIMIT, self.max_allowed_buy_volume)
            self.bid(self.best_ask, volume)

        elif self.max_allowed_buy_volume > 0:
            self.bid(taker_bot_price, min(CONVERSION_LIMIT, self.max_allowed_buy_volume))
        elif self.max_allowed_sell_volume > 0:
            self.ask(taker_bot_price, min(CONVERSION_LIMIT, self.max_allowed_sell_volume))

        self.conversions = max(min(-self.initial_position, CONVERSION_LIMIT), -CONVERSION_LIMIT)

        self.log('EXTERNAL', [ex_raw_bid, ex_raw_ask])
        self.log('TAKER_PRICE', taker_bot_price)
        self.log('ARBS', [round(ex_bid - self.best_ask, 1) if self.best_ask else 0, round(self.best_bid - ex_ask, 1) if self.best_bid else 0])

        return {self.name: self.orders}

    def get_conversions(self):
        return self.conversions


# ============================================
# MAIN TRADER
# ============================================
class Trader:
    def run(self, state: TradingState):
        result = {}
        new_trader_data = {}
        prints = {
            "GENERAL": {
                "TIMESTAMP": state.timestamp,
                "POSITIONS": state.position
            },
        }

        def export(prints):
            try:
                print(json.dumps(prints))
            except:
                pass

        option_trader = OptionTrader(state, prints, new_trader_data)
        hydrogel_trader = HydrogelTrader(state, prints, new_trader_data)

        result.update(option_trader.get_orders())
        result.update(hydrogel_trader.get_orders())

        conversions = hydrogel_trader.get_conversions()

        try:
            final_trader_data = json.dumps(new_trader_data)
        except:
            final_trader_data = ''

        export(prints)
        return result, conversions, final_trader_data


# ============================================
# BACKTEST ENGINE
# ============================================
def run_backtest(day: int = 1):
    """Run backtest on historical data"""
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
        hydrogel_row = ts_prices[ts_prices['product'] == 'HYDROGEL_PACK']
        if len(hydrogel_row) > 0:
            class ConvObs:
                def __init__(self, price):
                    self.bidPrice = price - 5
                    self.askPrice = price + 5
                    self.transportFees = 1
                    self.importTariff = 0.5
                    self.exportTariff = 0.5
                    self.sugarPrice = 0
                    self.sunlightIndex = 0
            
            h_mid = (hydrogel_row.iloc[0]['bid_price_1'] + hydrogel_row.iloc[0]['ask_price_1']) / 2
            obs.conversionObservations = {'HYDROGEL_PACK': ConvObs(h_mid)}
        
        # Build market trades
        market_trades = {}
        if len(trades) > 0:
            ts_trades = trades[trades['timestamp'] == ts]
            for _, row in ts_trades.iterrows():
                product = row['symbol']
                trade = Trade(
                    symbol=row['symbol'],
                    price=int(row['price']),
                    quantity=int(row['quantity']),
                    buyer=row.get('buyer', '') if pd.notna(row.get('buyer', '')) else None,
                    seller=row.get('seller', '') if pd.notna(row.get('seller', '')) else None,
                    timestamp=ts
                )
                market_trades.setdefault(product, []).append(trade)
        
        state = TradingState(
            timestamp=ts,
            listings={},
            order_depths=order_depths,
            own_trades={},
            market_trades=market_trades,
            position=dict(positions),
            observations=obs
        )
        
        trader = Trader()
        try:
            result, conversions, _ = trader.run(state)
            
            for product, orders in result.items():
                for order in orders:
                    if product not in order_depths:
                        continue
                    
                    if order.quantity > 0:  # BUY
                        cost = order.price * order.quantity
                        if cash >= cost:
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
                print(f"  Error at ts={ts}: {e}")
            continue
    
    print("\n")
    
    # Calculate final P&L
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
            print(f"  {product}: {pos} @ {final_prices[product]:.2f} = ${pos * final_prices[product]:,.0f}")
    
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
    print(f"Total Trades: {len(trades_log)}")
    
    if trades_log:
        pd.DataFrame(trades_log).to_csv(f'backtest_day_{day}.csv', index=False)
    
    return {'day': day, 'pnl': pnl, 'return': pnl / 1_000_000 * 100, 'trades': len(trades_log)}


# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    print("=" * 70)
    print("ROUND 4 BACKTEST - COMPLETE")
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
            print(f"  Day {r['day']}: ${r['pnl']:,.0f} ({r['return']:.2f}%) | {r['trades']} trades")