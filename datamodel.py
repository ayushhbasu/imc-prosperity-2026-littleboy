"""
Standard IMC Prosperity datamodel.py
Compatible with Prosperity 3 / Prosperity 4 trading engine.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any


# ── Types ─────────────────────────────────────────────────────────────────────

Symbol   = str
Product  = str
Position = int
UserId   = str
ObsId    = str


# ── Order ─────────────────────────────────────────────────────────────────────

@dataclass
class Order:
    symbol:   Symbol
    price:    int
    quantity: int   # positive = buy, negative = sell

    def __repr__(self) -> str:
        return f"Order({self.symbol}, {self.price}, {self.quantity})"


# ── Trade ─────────────────────────────────────────────────────────────────────

@dataclass
class Trade:
    symbol:    Symbol
    price:     int
    quantity:  int
    buyer:     Optional[UserId] = None
    seller:    Optional[UserId] = None
    timestamp: int = 0

    def __repr__(self) -> str:
        return (
            f"Trade({self.symbol}, {self.price}, {self.quantity}, "
            f"buyer={self.buyer}, seller={self.seller})"
        )


# ── OrderDepth ────────────────────────────────────────────────────────────────

@dataclass
class OrderDepth:
    """
    buy_orders:  {price: volume}  — volumes are POSITIVE
    sell_orders: {price: volume}  — volumes are NEGATIVE
    """
    buy_orders:  Dict[int, int] = field(default_factory=dict)
    sell_orders: Dict[int, int] = field(default_factory=dict)


# ── Listing ───────────────────────────────────────────────────────────────────

@dataclass
class Listing:
    symbol:       Symbol
    product:      Product
    denomination: str


# ── ConversionObservation ─────────────────────────────────────────────────────

@dataclass
class ConversionObservation:
    bidPrice:       float
    askPrice:       float
    transportFees:  float
    exportTariff:   float
    importTariff:   float
    sugarPrice:     float = 0.0
    sunlightIndex:  float = 0.0


# ── Observation ───────────────────────────────────────────────────────────────

@dataclass
class Observation:
    plainValueObservations: Dict[ObsId, Any] = field(default_factory=dict)
    conversionObservations: Dict[Product, ConversionObservation] = field(
        default_factory=dict
    )


# ── TradingState ──────────────────────────────────────────────────────────────

@dataclass
class TradingState:
    traderData:     str
    timestamp:      int
    listings:       Dict[Symbol, Listing]
    order_depths:   Dict[Symbol, OrderDepth]
    own_trades:     Dict[Symbol, List[Trade]]
    market_trades:  Dict[Symbol, List[Trade]]
    position:       Dict[Product, Position]
    observations:   Observation

    def __repr__(self) -> str:
        return (
            f"TradingState(timestamp={self.timestamp}, "
            f"products={list(self.order_depths.keys())})"
        )
