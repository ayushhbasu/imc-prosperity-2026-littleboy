from datamodel import TradingState, Order
from typing import Dict, List

class Trader:
    def bid(self):
        return 50
    
    def run(self, state: TradingState) -> Dict[str, List[Order]]:
        result = {}
        
        # Calculate what your PnL should be from manual challenge
        # This is FIXED regardless of trading
        research_value = 200000 * 1.0986 / 4.605  # log(1.5)/log(2)
        scale_value = 7 * 0.4
        estimated_manual = (research_value * scale_value * 0.5) - 50000
        # 0.5 is assumed middle speed rank
        
        print(f"Estimated Manual PnL (middle speed): {estimated_manual:.0f}")
        print(f"Positions: Osmium={state.position.get('ASH_COATED_OSMIUM', 0)}, Pepper={state.position.get('INTARIAN_PEPPER_ROOT', 0)}")
        
        # DO ABSOLUTELY NOTHING - just hold
        # This isolates whether the problem is trading or manual challenge
        for product in ['ASH_COATED_OSMIUM', 'INTARIAN_PEPPER_ROOT']:
            result[product] = []
        
        return result