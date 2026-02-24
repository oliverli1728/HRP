"""
Stage 2: Instrument-Aware Alpha Transport (v2)
===============================================

Major changes from v1:
1. PUT SPREAD support — dramatically cheaper than naked puts
   Buy near-ATM put, sell further OTM put → defined risk, lower cost
2. COLLAR support — buy put, sell OTM call → can be zero-cost
3. Better cost model for small accounts ($5-8k per position)
4. Relaxed filters — we want to FIND hedges, not filter them all out
5. Multi-structure candidate generation before DP solve
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass
import pandas as pd

from ..core import (
    EquityPosition, OptionContract, OptionType,
    HedgePosition, HedgeStructure, HedgedBlock
)


@dataclass
class HedgeCandidate:
    """A candidate hedge — can be single put, put spread, or collar."""
    contracts: list          # OptionContract(s) involved
    quantities: list         # +1 = long, -1 = short
    structure: HedgeStructure
    max_units: int           # Max number of this structure we can buy
    delta_per_unit: float    # Net delta per unit
    cost_per_unit: float     # Net cost per unit (can be negative for collars)
    theta_per_unit: float    # Net daily theta per unit
    effectiveness: float     # |delta_per_unit| / max(cost_per_unit, 0.01)
    description: str


class HedgeKnapsackSolver:
    """
    v2: Supports single puts, put spreads, and collars.
    
    Put spread example (on SOFI at $14):
      Buy 1x $14 put (ATM), Sell 1x $12 put (OTM)
      Net cost: $1.20 - $0.40 = $0.80 per share ($80 per spread)
      Net delta: -0.50 - (-0.15) = -0.35 per share (-35 per spread)
      Max loss on hedge: $2.00 per share (strike width - premium)
      
    vs single $14 put:
      Cost: $1.20 per share ($120 per contract)
      Delta: -0.50 per share (-50 per contract)
      
    Spread gets 35 delta for $80 vs 50 delta for $120.
    Effectiveness: 0.44 vs 0.42 — spread wins on cost-efficiency.
    """

    def __init__(self,
                 equity_position: EquityPosition,
                 options_chain: list,
                 budget_pct: float = 0.08,           # 8% of notional (up from 5%)
                 delta_tolerance: float = 0.15,
                 min_open_interest: int = 30,         # Relaxed from 50
                 max_spread_pct: float = 0.30,        # Relaxed from 25%
                 min_dte: int = 14,
                 max_contracts_per_strike: int = 5,
                 holding_period_days: int = 30,
                 enable_spreads: bool = True,
                 enable_collars: bool = True,
                 ):
        self.equity = equity_position
        self.chain = options_chain
        self.budget = budget_pct * equity_position.notional
        self.delta_target = -equity_position.delta
        self.delta_tolerance = delta_tolerance * abs(equity_position.delta)
        self.min_oi = min_open_interest
        self.max_spread = max_spread_pct
        self.min_dte = min_dte
        self.max_contracts = max_contracts_per_strike
        self.holding_days = holding_period_days
        self.enable_spreads = enable_spreads
        self.enable_collars = enable_collars

    def _filter_options(self):
        """Get puts and calls that pass basic liquidity filters."""
        puts = []
        calls = []
        spot = self.equity.current_price
        
        for opt in self.chain:
            if opt.expiry_days < self.min_dte:
                continue
            if opt.open_interest < self.min_oi:
                continue
            if opt.spread_pct > self.max_spread:
                continue
            
            moneyness = opt.strike / spot
            if opt.option_type == OptionType.PUT:
                if 0.65 <= moneyness <= 1.05:
                    puts.append(opt)
            else:
                if 0.95 <= moneyness <= 1.35:
                    calls.append(opt)
        
        puts.sort(key=lambda o: o.strike, reverse=True)
        calls.sort(key=lambda o: o.strike)
        return puts, calls

    def generate_candidates(self) -> list:
        """
        Generate all candidate hedge structures:
        1. Single puts (traditional)
        2. Put spreads (buy high strike, sell low strike)
        3. Collars (buy put, sell call)
        """
        puts, calls = self._filter_options()
        candidates = []
        
        # 1. SINGLE PUTS
        for put in puts:
            cost = put.ask * 100
            delta = put.contract_delta
            theta = put.theta * 100
            
            if cost <= 0 or delta >= 0:
                continue
                
            max_q = min(
                self.max_contracts,
                max(1, put.open_interest // 20),
                max(1, int(self.budget / cost)) if cost > 0 else 0,
            )
            eff = abs(delta) / max(cost, 1)
            
            candidates.append(HedgeCandidate(
                contracts=[put], quantities=[1],
                structure=HedgeStructure.SINGLE_PUT,
                max_units=max_q,
                delta_per_unit=delta,
                cost_per_unit=cost,
                theta_per_unit=theta,
                effectiveness=eff,
                description=f"PUT K={put.strike:.0f} Δ={delta:.0f} ${cost:.0f}",
            ))
        
        # 2. PUT SPREADS (buy near-ATM put, sell further OTM put)
        if self.enable_spreads and len(puts) >= 2:
            for i, long_put in enumerate(puts):
                for short_put in puts[i+1:]:
                    if long_put.strike <= short_put.strike:
                        continue
                    
                    width = long_put.strike - short_put.strike
                    if width <= 0 or width > self.equity.current_price * 0.15:
                        continue
                    
                    net_cost = (long_put.ask - short_put.bid) * 100
                    net_delta = (long_put.delta - short_put.delta) * 100
                    net_theta = (long_put.theta - short_put.theta) * 100
                    
                    if net_cost <= 0 or net_delta >= 0:
                        continue
                    
                    max_q = min(
                        self.max_contracts,
                        max(1, min(long_put.open_interest, short_put.open_interest) // 20),
                        max(1, int(self.budget / net_cost)) if net_cost > 0 else 0,
                    )
                    eff = abs(net_delta) / max(net_cost, 1)
                    
                    candidates.append(HedgeCandidate(
                        contracts=[long_put, short_put],
                        quantities=[1, -1],
                        structure=HedgeStructure.PUT_SPREAD,
                        max_units=max_q,
                        delta_per_unit=net_delta,
                        cost_per_unit=net_cost,
                        theta_per_unit=net_theta,
                        effectiveness=eff,
                        description=f"SPREAD {long_put.strike:.0f}/{short_put.strike:.0f} "
                                    f"Δ={net_delta:.0f} ${net_cost:.0f}",
                    ))
        
        # 3. COLLARS (buy put, sell call)
        if self.enable_collars and puts and calls:
            # Find near-ATM put and OTM call
            spot = self.equity.current_price
            for put in puts[:5]:  # Top 5 puts by strike
                for call in calls[:5]:
                    if call.strike <= spot * 1.02:  # Call must be OTM
                        continue
                    
                    net_cost = (put.ask - call.bid) * 100  # Can be negative!
                    net_delta = (put.delta - call.delta) * 100
                    net_theta = (put.theta - call.theta) * 100
                    
                    if net_delta >= 0:
                        continue
                    
                    # For collars, negative cost means we GET paid
                    effective_cost = max(net_cost, 0)
                    max_q = min(
                        self.max_contracts,
                        max(1, min(put.open_interest, call.open_interest) // 20),
                    )
                    if effective_cost > 0:
                        max_q = min(max_q, max(1, int(self.budget / effective_cost)))
                    
                    eff = abs(net_delta) / max(effective_cost, 1)
                    
                    candidates.append(HedgeCandidate(
                        contracts=[put, call],
                        quantities=[1, -1],
                        structure=HedgeStructure.COLLAR,
                        max_units=max_q,
                        delta_per_unit=net_delta,
                        cost_per_unit=net_cost,
                        theta_per_unit=net_theta,
                        effectiveness=eff,
                        description=f"COLLAR P{put.strike:.0f}/C{call.strike:.0f} "
                                    f"Δ={net_delta:.0f} ${net_cost:.0f}",
                    ))
        
        candidates.sort(key=lambda c: c.effectiveness, reverse=True)
        return candidates

    def solve(self) -> Optional[HedgePosition]:
        """Solve via greedy + DP refinement."""
        candidates = self.generate_candidates()
        if not candidates:
            return None
        
        # Cap for tractability
        candidates = candidates[:25]
        
        # Greedy first
        best_solution = self._greedy_solve(candidates)
        
        # DP refinement on top candidates
        dp_solution = self._dp_solve(candidates[:12])
        
        if dp_solution is not None:
            greedy_delta = self._solution_delta(best_solution, candidates) if best_solution else float('inf')
            dp_delta = self._solution_delta(dp_solution, candidates[:12])
            g_res = abs(greedy_delta - self.delta_target) if best_solution else float('inf')
            d_res = abs(dp_delta - self.delta_target)
            if d_res < g_res:
                best_solution = dp_solution
                candidates = candidates[:12]
        
        if best_solution is None or not any(q > 0 for q in best_solution):
            return None
        
        # Build HedgePosition
        all_contracts = []
        all_quantities = []
        for i, qty in enumerate(best_solution):
            if qty > 0:
                cand = candidates[i]
                for c, q in zip(cand.contracts, cand.quantities):
                    all_contracts.append(c)
                    all_quantities.append(q * qty)
        
        if not all_contracts:
            return None
        
        # Determine structure type
        structures_used = set(candidates[i].structure for i, q in enumerate(best_solution) if q > 0)
        if len(structures_used) == 1:
            structure = structures_used.pop()
        else:
            structure = HedgeStructure.CUSTOM
        
        hedge = HedgePosition(
            contracts=all_contracts,
            quantities=all_quantities,
            structure=structure,
        )
        
        # Viability check: hedge should reduce delta by at least 30%
        net_delta = self.equity.delta + hedge.net_delta
        if abs(net_delta) > abs(self.equity.delta) * 0.70:
            return None
        
        return hedge

    def _greedy_solve(self, candidates):
        remaining_budget = self.budget
        remaining_delta = self.delta_target
        solution = [0] * len(candidates)

        for i, cand in enumerate(candidates):
            if remaining_budget <= 0 and cand.cost_per_unit > 0:
                continue
            if abs(remaining_delta) < abs(self.delta_target) * 0.05:
                break

            if cand.delta_per_unit == 0:
                continue
            
            max_affordable = cand.max_units
            if cand.cost_per_unit > 0:
                max_affordable = min(max_affordable, max(0, int(remaining_budget / cand.cost_per_unit)))
            
            needed = remaining_delta / cand.delta_per_unit
            qty = min(max_affordable, max(1, int(abs(needed))))
            
            if qty <= 0:
                continue

            solution[i] = qty
            remaining_budget -= qty * cand.cost_per_unit
            remaining_delta -= qty * cand.delta_per_unit

        return solution if any(q > 0 for q in solution) else None

    def _dp_solve(self, candidates):
        n = len(candidates)
        if n == 0:
            return None
        
        step = max(1, int(self.budget / 200))
        budget_slots = int(self.budget / step) + 1
        if budget_slots <= 0:
            return None
        
        dp = [(0.0, [0] * n)] * budget_slots

        for i in range(n):
            new_dp = list(dp)
            cand = candidates[i]
            cost_slots = max(0, int(cand.cost_per_unit / step))
            
            for qty in range(1, cand.max_units + 1):
                total_slots = cost_slots * qty
                delta_add = cand.delta_per_unit * qty

                for j in range(max(0, total_slots), budget_slots):
                    prev_j = j - total_slots
                    if prev_j < 0 or prev_j >= budget_slots:
                        continue
                    prev_delta, prev_sol = dp[prev_j]
                    new_delta = prev_delta + delta_add
                    curr_delta, _ = new_dp[j]

                    if abs(new_delta - self.delta_target) < abs(curr_delta - self.delta_target):
                        new_sol = prev_sol.copy()
                        new_sol[i] = qty
                        new_dp[j] = (new_delta, new_sol)

            dp = new_dp

        best_residual = float('inf')
        best_sol = None
        for delta, sol in dp:
            residual = abs(delta - self.delta_target)
            if residual < best_residual:
                best_residual = residual
                best_sol = sol
        return best_sol

    def _solution_delta(self, solution, candidates):
        return sum(q * c.delta_per_unit for q, c in zip(solution, candidates))

    def _solution_cost(self, solution, candidates):
        return sum(q * c.cost_per_unit for q, c in zip(solution, candidates))

    def diagnostics(self) -> dict:
        candidates = self.generate_candidates()
        by_type = {}
        for c in candidates:
            t = c.structure.value
            by_type[t] = by_type.get(t, 0) + 1
        
        return {
            'equity_ticker': self.equity.ticker,
            'equity_delta': self.equity.delta,
            'equity_notional': f"${self.equity.notional:,.0f}",
            'hedge_budget': f"${self.budget:,.0f}",
            'delta_target': f"{self.delta_target:.1f}",
            'candidates_by_type': by_type,
            'total_candidates': len(candidates),
            'top_5': [
                {'type': c.structure.value, 'desc': c.description,
                 'eff': f"{c.effectiveness:.4f}", 'max': c.max_units}
                for c in candidates[:5]
            ],
        }


def build_hedged_block(equity, chain, returns, market_returns, hedge_params=None):
    params = hedge_params or {}
    solver = HedgeKnapsackSolver(equity, chain, **params)
    hedge = solver.solve()

    block = HedgedBlock(
        ticker=equity.ticker,
        asset_class=equity.asset_class,
        conviction_score=equity.conviction_score,
        equity=equity,
        hedge=hedge,
    )

    hedged_returns = _compute_hedged_returns(equity, hedge, returns, market_returns)
    block.set_returns(hedged_returns)
    return block


def _compute_hedged_returns(equity, hedge, equity_returns, market_returns):
    if hedge is None:
        return equity_returns

    notional = equity.notional
    hedge_cost = abs(hedge.total_cost)
    equity_pnl = equity_returns * notional

    hedge_delta = hedge.net_delta
    hedge_gamma = hedge.net_gamma
    hedge_theta = hedge.net_theta
    price_moves = equity_returns * equity.current_price

    hedge_pnl = (
        hedge_delta * price_moves
        + 0.5 * hedge_gamma * price_moves**2
        + hedge_theta
    )

    total_capital = notional + max(hedge_cost, 0)
    net_returns = (equity_pnl + hedge_pnl) / total_capital
    return net_returns
