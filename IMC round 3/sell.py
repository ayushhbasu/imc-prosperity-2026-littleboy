"""
IMC Prosperity Round 3 - FINAL SUBMISSION
Strategy: Sell overpriced options (VEV_5100, 5200, 5300, 5400)
Expected Return: ~7% ($70k on $1M)
"""

from typing import Dict, List

# Position limits
MAX_SHORT = 500
TRADE_SIZE = 10

# Track positions (negative = short)
positions = {
    'VEV_5100': 0,
    'VEV_5200': 0,
    'VEV_5300': 0,
    'VEV_5400': 0,
}

def trade(timestamp: int, market_data: Dict) -> List[Dict]:
    """
    Called by IMC platform at each timestamp
    Returns list of trades to execute
    """
    trades = []
    
    # Get Velvetfruit price (underlying)
    velvet = market_data.get("VELVETFRUIT_EXTRACT", {})
    velvet_price = velvet.get("mid", 0)
    
    if velvet_price == 0:
        return []
    
    # Products to sell (with minimum edge thresholds)
    sell_products = [
        ('VEV_5100', 5100, 5),   # (product, strike, min_edge)
        ('VEV_5200', 5200, 10),
        ('VEV_5300', 5300, 15),
        ('VEV_5400', 5400, 20),
    ]
    
    for product, strike, min_edge in sell_products:
        data = market_data.get(product, {})
        bid = data.get("bid", 0)
        
        if bid == 0:
            continue
        
        # Calculate intrinsic value and edge
        intrinsic = max(0, velvet_price - strike)
        edge = bid - intrinsic
        
        current_short = positions.get(product, 0)
        
        # Sell if option is overpriced and we haven't hit max position
        if edge > min_edge and current_short > -MAX_SHORT:
            volume = min(TRADE_SIZE, MAX_SHORT + current_short)
            if volume > 0:
                trades.append({
                    "product": product,
                    "side": "sell",
                    "price": bid,
                    "volume": volume
                })
                positions[product] = current_short - volume
    
    return trades