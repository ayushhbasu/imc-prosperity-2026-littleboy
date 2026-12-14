"""
IMC Prosperity Round 3 - Championship Strategy
Sell overpriced options + hedge with Hydrogel
"""

from typing import Dict, List

# Position limits
MAX_SHORT = 500  # Increased for higher profit
TRADE_SIZE = 10

# Track positions (negative = short)
short_positions = {}
hydrogel_positions = {}

def trade(timestamp: int, market_data: Dict) -> List[Dict]:
    trades = []
    
    # Get Velvetfruit price
    velvet = market_data.get("VELVETFRUIT_EXTRACT", {})
    velvet_price = velvet.get("mid", 0)
    
    # Get Hydrogel price for hedging
    hydrogel = market_data.get("HYDROGEL_PACK", {})
    hydrogel_price = hydrogel.get("mid", 0)
    hydrogel_bid = hydrogel.get("bid", 0)
    hydrogel_ask = hydrogel.get("ask", 0)
    
    if velvet_price == 0:
        return []
    
    # Products to sell (all options, prioritized by edge)
    sell_products = [
        ('VEV_5400', 5400, 20),   # (product, strike, min_edge)
        ('VEV_5300', 5300, 15),
        ('VEV_5200', 5200, 10),
        ('VEV_5100', 5100, 5),
        ('VEV_5000', 5000, 3),
    ]
    
    for product, strike, min_edge in sell_products:
        data = market_data.get(product, {})
        bid = data.get("bid", 0)
        
        if bid == 0:
            continue
        
        intrinsic = max(0, velvet_price - strike)
        edge = bid - intrinsic
        
        current_short = short_positions.get(product, 0)
        
        # Sell if edge > min_edge and we have room
        if edge > min_edge and current_short > -MAX_SHORT:
            # Scale volume based on edge size
            if edge > 30:
                volume = TRADE_SIZE * 3
            elif edge > 15:
                volume = TRADE_SIZE * 2
            else:
                volume = TRADE_SIZE
            
            volume = min(volume, MAX_SHORT + current_short)
            
            if volume > 0:
                trades.append({
                    "product": product,
                    "side": "sell",
                    "price": bid,
                    "volume": volume
                })
                short_positions[product] = current_short - volume
    
    # Hedge: Buy Hydrogel when selling VEV options
    total_short = sum(-v for v in short_positions.values() if v < 0)
    current_hydrogel = hydrogel_positions.get("HYDROGEL_PACK", 0)
    
    if total_short > 0 and hydrogel_ask > 0:
        # Hedge ratio: 1 Hydrogel per 10 VEV options sold
        target_hydrogel = total_short // 10
        to_buy = min(target_hydrogel - current_hydrogel, TRADE_SIZE * 2)
        
        if to_buy > 0:
            trades.append({
                "product": "HYDROGEL_PACK",
                "side": "buy",
                "price": hydrogel_ask,
                "volume": to_buy
            })
            hydrogel_positions["HYDROGEL_PACK"] = current_hydrogel + to_buy
    
    # Close hedge if VEV positions are closed
    elif total_short == 0 and current_hydrogel > 0 and hydrogel_bid > 0:
        trades.append({
            "product": "HYDROGEL_PACK",
            "side": "sell",
            "price": hydrogel_bid,
            "volume": current_hydrogel
        })
        hydrogel_positions["HYDROGEL_PACK"] = 0
    
    return trades