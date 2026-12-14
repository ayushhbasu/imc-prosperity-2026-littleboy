"""
IMC Prosperity Round 3 - Championship Strategy
Momentum + Order Book Imbalance + Cross-Asset Hedging
"""

from typing import Dict, List
from collections import deque

# Strategy parameters
LOOKBACK = 20          # timestamps for momentum
MOMENTUM_THRESHOLD = 5  # XIREC move to trigger
TRADE_SIZE = 10
MAX_POSITION = 200

# State tracking
velvet_prices = deque(maxlen=LOOKBACK)
hydrogel_prices = deque(maxlen=LOOKBACK)
positions = {}
last_trade_ts = {}

def get_momentum(prices: deque) -> float:
    """Calculate price momentum over lookback period"""
    if len(prices) < LOOKBACK:
        return 0
    return prices[-1] - prices[0]

def get_imbalance(data: Dict) -> float:
    """Calculate order book imbalance"""
    bid_vol = data.get("bid_volume_1", 0)
    ask_vol = data.get("ask_volume_1", 0)
    total = bid_vol + ask_vol
    if total == 0:
        return 0
    return (bid_vol - ask_vol) / total

def trade(timestamp: int, market_data: Dict) -> List[Dict]:
    trades = []
    
    # Get current prices
    velvet = market_data.get("VELVETFRUIT_EXTRACT", {})
    velvet_price = velvet.get("mid", 0)
    velvet_bid = velvet.get("bid", 0)
    velvet_ask = velvet.get("ask", 0)
    
    hydrogel = market_data.get("HYDROGEL_PACK", {})
    hydrogel_price = hydrogel.get("mid", 0)
    
    if velvet_price == 0:
        return []
    
    # Update price history
    velvet_prices.append(velvet_price)
    hydrogel_prices.append(hydrogel_price)
    
    # === STRATEGY 1: Momentum Trading ===
    velvet_momentum = get_momentum(velvet_prices)
    
    # Buy VEV_5000 (ATM) when momentum is strong upward
    if velvet_momentum > MOMENTUM_THRESHOLD:
        vev_5000 = market_data.get("VEV_5000", {})
        ask = vev_5000.get("ask", 0)
        current_pos = positions.get("VEV_5000", 0)
        
        if ask > 0 and current_pos < MAX_POSITION:
            trades.append({
                "product": "VEV_5000",
                "side": "buy",
                "price": ask,
                "volume": min(TRADE_SIZE, MAX_POSITION - current_pos)
            })
    
    # Sell VEV_5000 when momentum is strong downward
    elif velvet_momentum < -MOMENTUM_THRESHOLD:
        vev_5000 = market_data.get("VEV_5000", {})
        bid = vev_5000.get("bid", 0)
        current_pos = positions.get("VEV_5000", 0)
        
        if bid > 0 and current_pos > -MAX_POSITION:
            trades.append({
                "product": "VEV_5000",
                "side": "sell",
                "price": bid,
                "volume": min(TRADE_SIZE, current_pos + MAX_POSITION)
            })
    
    # === STRATEGY 2: Order Book Imbalance ===
    for product in ["VEV_5000", "VEV_5100", "VEV_5200"]:
        data = market_data.get(product, {})
        imbalance = get_imbalance(data)
        
        # Skip if we just traded this product
        if timestamp - last_trade_ts.get(product, -1000) < 500:
            continue
        
        # Strong buy pressure (imbalance > 0.3)
        if imbalance > 0.3:
            ask = data.get("ask", 0)
            current_pos = positions.get(product, 0)
            if ask > 0 and current_pos < MAX_POSITION:
                trades.append({
                    "product": product,
                    "side": "buy",
                    "price": ask,
                    "volume": TRADE_SIZE
                })
                last_trade_ts[product] = timestamp
        
        # Strong sell pressure (imbalance < -0.3)
        elif imbalance < -0.3:
            bid = data.get("bid", 0)
            current_pos = positions.get(product, 0)
            if bid > 0 and current_pos > -MAX_POSITION:
                trades.append({
                    "product": product,
                    "side": "sell",
                    "price": bid,
                    "volume": TRADE_SIZE
                })
                last_trade_ts[product] = timestamp
    
    # === STRATEGY 3: Cross-Asset Hedge ===
    # When Hydrogel and Velvetfruit diverge, pairs trade
    if len(hydrogel_prices) == LOOKBACK and len(velvet_prices) == LOOKBACK:
        hydrogel_move = hydrogel_prices[-1] - hydrogel_prices[0]
        velvet_move = velvet_prices[-1] - velvet_prices[0]
        
        # Normally: Hydrogel down = Velvetfruit up
        correlation = hydrogel_move * velvet_move
        
        # If negative correlation breaks (both move same direction)
        if correlation > 0 and abs(velvet_move) > 10:
            # Hedge: buy Hydrogel, sell VEV_5000
            hydrogel_ask = hydrogel.get("ask", 0)
            if hydrogel_ask > 0:
                trades.append({
                    "product": "HYDROGEL_PACK",
                    "side": "buy",
                    "price": hydrogel_ask,
                    "volume": TRADE_SIZE
                })
    
    # Update positions
    for trade in trades:
        product = trade["product"]
        side = trade["side"]
        volume = trade["volume"]
        current = positions.get(product, 0)
        
        if side == "buy":
            positions[product] = current + volume
        else:
            positions[product] = current - volume
    
    return trades