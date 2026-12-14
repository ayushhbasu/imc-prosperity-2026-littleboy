from datamodel import Order, TradingState, OrderDepth, Trade, UserId, Symbol
from typing import Dict, List, Tuple
import math
import statistics

class HighPnLAlgo:
    def __init__(self):
        # Track counterparty behavior
        self.counterparty_bias = {}  # {user_id: {"buy_bias": float, "sell_bias": float, "trades": int}}
        self.fair_prices = {}  # {symbol: last_fair_price}
        self.price_history = {sym: [] for sym in ["HYDROGEL_PACK", "VELVETFRUIT_EXTRACT"] + [f"VELVETFRUIT_EXTRACT_VOUCHER_{i}" for i in range(10)]}
        
        # Known exploitable IDs (you'll discover more from live data)
        self.panick_seller_ids = ["PANIC_SELLER", "FEARFUL_TRADER", "NERVOUS_BOT"]
        self.greedy_buyer_ids = ["GREEDY_BUYER", "DESPERATE_BUYER", "WHALE_ALGO"]
        self.slow_bot_ids = ["SLOW_BUT_STEADY", "LAGGING_ARB", "TURTLE_TRADER"]
        
        # Position limits
        self.position_limits = {
            "HYDROGEL_PACK": 200,
            "VELVETFRUIT_EXTRACT": 200,
            "VELVETFRUIT_EXTRACT_VOUCHER": 300  # per voucher, 10 vouchers total
        }
        
    def get_fair_price(self, symbol: str, order_depth: OrderDepth) -> float:
        """Calculate fair price as mid price of best bid/ask"""
        best_bid = max(order_depth.buy_orders.keys()) if order_depth.buy_orders else None
        best_ask = min(order_depth.sell_orders.keys()) if order_depth.sell_orders else None
        if best_bid and best_ask:
            return (best_bid + best_ask) / 2.0
        elif best_bid:
            return float(best_bid)
        elif best_ask:
            return float(best_ask)
        return self.fair_prices.get(symbol, 10000.0)
    
    def update_counterparty_biases(self, trades: List[Trade]):
        """Analyze each trade to identify which counterparties are systematically wrong"""
        for trade in trades:
            if trade.buyer == "SUBMISSION" or trade.seller == "SUBMISSION":
                continue  # Skip our own trades for bias calculation
            
            fair_price = self.get_fair_price(trade.symbol, {})  # Need order depth - simplified
            
            # If buyer paid > fair, they overpaid
            if trade.price > fair_price:
                bias = trade.price - fair_price
                self._update_bias(trade.buyer, "buy_bias", bias)
            
            # If seller accepted < fair, they under-sold
            if trade.price < fair_price:
                bias = fair_price - trade.price
                self._update_bias(trade.seller, "sell_bias", bias)
    
    def _update_bias(self, user_id: UserId, bias_type: str, bias_value: float):
        if user_id not in self.counterparty_bias:
            self.counterparty_bias[user_id] = {"buy_bias": 0.0, "sell_bias": 0.0, "trades": 0}
        self.counterparty_bias[user_id][bias_type] = (
            (self.counterparty_bias[user_id][bias_type] * self.counterparty_bias[user_id]["trades"] + bias_value) /
            (self.counterparty_bias[user_id]["trades"] + 1)
        )
        self.counterparty_bias[user_id]["trades"] += 1
    
    def execute_predatory_trading(self, state: TradingState) -> Dict[Symbol, List[Order]]:
        orders = {}
        
        for symbol in ["HYDROGEL_PACK", "VELVETFRUIT_EXTRACT"]:
            if symbol not in state.order_depths:
                continue
                
            order_depth = state.order_depths[symbol]
            fair = self.get_fair_price(symbol, order_depth)
            position = state.position.get(symbol, 0)
            limit = self.position_limits[symbol]
            
            orders[symbol] = []
            
            # === STRATEGY 1: Front-run slow bots ===
            # Look for large orders from slow bots in the order book
            # (This requires trade history - simplified here)
            # Instead: aggressive market making with skew based on counterparty detection
            
            # === STRATEGY 2: Feed the greedy buyers ===
            # If any counterparty historically overpays (buy_bias > 0), sell to them at premium
            greedy_ask_price = int(fair * 1.005)  # 0.5% premium
            
            # Sell at premium if we can sell to greedy buyers
            if position > -limit and greedy_ask_price in order_depth.sell_orders:
                # Check if greedy buyer is on the other side (simplified - would need trade matching)
                orders[symbol].append(Order(symbol, greedy_ask_price, -10))
            
            # === STRATEGY 3: Front-run panic sellers ===
            # If price dropped >1% in last few ticks, prepare to buy cheap
            self.price_history[symbol].append(fair)
            if len(self.price_history[symbol]) > 10:
                self.price_history[symbol].pop(0)
            
            if len(self.price_history[symbol]) >= 5:
                recent_prices = self.price_history[symbol][-5:]
                price_change = (recent_prices[-1] - recent_prices[0]) / recent_prices[0]
                
                if price_change < -0.01:  # 1% drop
                    # Panic likely incoming - place low buy orders
                    low_bid = int(fair * 0.99)
                    if position < limit:
                        orders[symbol].append(Order(symbol, low_bid, 15))
            
            # === STRATEGY 4: Voucher arbitrage (huge PnL) ===
            # Vouchers are options on Velvetfruit - if you spot mispricing, hammer it
            # This requires pricing each voucher via Black-Scholes
            if symbol == "VELVETFRUIT_EXTRACT":
                # Check voucher mispricings against the underlying
                for i in range(10):
                    voucher_sym = f"VELVETFRUIT_EXTRACT_VOUCHER_{i}"
                    if voucher_sym in state.order_depths:
                        voucher_depth = state.order_depths[voucher_sym]
                        voucher_fair = self.price_voucher(i, fair)  # Implement pricing model
                        voucher_mid = self.get_fair_price(voucher_sym, voucher_depth)
                        
                        # Large mispricing? Trade it
                        if voucher_mid > voucher_fair * 1.02 and position > -limit:
                            # Voucher overpriced - sell
                            orders[voucher_sym] = [Order(voucher_sym, int(voucher_mid), -20)]
                        elif voucher_mid < voucher_fair * 0.98 and position < limit:
                            # Voucher underpriced - buy
                            orders[voucher_sym] = [Order(voucher_sym, int(voucher_mid), 20)]
        
        return orders
    
    def price_voucher(self, voucher_index: int, spot: float) -> float:
        """
        Price a Velvetfruit voucher (option) using Black-Scholes.
        Vouchers have different strikes - you must infer from live data or round doc.
        This is a placeholder.
        """
        # Example: strikes at 5000, 6000, 7000... based on voucher index
        # In Round 3, strikes were $5000, $6000, ... $14000 for 10 vouchers
        strike = 5000 + (voucher_index * 1000)
        vol = 0.25  # 25% annual vol estimate
        tte = 4 / 252  # 4 days to expiry in years
        # Very simplified - use actual Black-Scholes in production
        return max(spot - strike, 0) * 0.5  # Rough approx
    
    def run(self, state: TradingState) -> Dict[Symbol, List[Order]]:
        # Update counterparty biases from new trades
        all_trades = []
        for symbol_trades in state.trades.values():
            all_trades.extend(symbol_trades)
        self.update_counterparty_biases(all_trades)
        
        # Generate predatory orders
        return self.execute_predatory_trading(state)

# Main handler required by IMC
def run(state: TradingState) -> Dict[Symbol, List[Order]]:
    algo = HighPnLAlgo()
    return algo.run(state)