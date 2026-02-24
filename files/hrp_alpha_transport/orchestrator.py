"""Portfolio Orchestrator — composes Stage 1 → 2 → 3."""

import numpy as np
import pandas as pd
from typing import Optional

from .core import AssetClass, EquityPosition, HedgedBlock, Portfolio
from .data.market_data import SyntheticMarketData
from .stage1_selection.scoring import ConvictionScorer
from .stage2_hedging.knapsack_solver import HedgeKnapsackSolver, build_hedged_block
from .stage3_allocation.constrained_hrp import ConstrainedHRP


class PortfolioOrchestrator:

    def __init__(self,
                 tickers=None,
                 conviction_threshold=0.40,
                 max_positions=10,
                 conviction_overrides=None,
                 hedge_budget_pct=0.08,
                 delta_tolerance=0.15,
                 enable_hedging=True,
                 constraints=None,
                 linkage_method='single',
                 data_source=None,
                 returns=None,
                 total_capital=50000,
                 seed=42):
        self.tickers = tickers or list(SyntheticMarketData.UNIVERSE.keys())
        self.conviction_threshold = conviction_threshold
        self.max_positions = max_positions
        self.conviction_overrides = conviction_overrides or {}
        self.hedge_budget_pct = hedge_budget_pct
        self.delta_tolerance = delta_tolerance
        self.enable_hedging = enable_hedging
        self.constraints = constraints or {}
        self.linkage_method = linkage_method
        self.total_capital = total_capital
        self.seed = seed
        self.data = data_source or SyntheticMarketData(seed=seed)
        self._returns = returns
        self._prices = None

    def run(self, verbose=True):
        if verbose:
            print("=" * 70)
            print("  HRP WITH INSTRUMENT-AWARE ALPHA TRANSPORT (v2)")
            print("=" * 70)

        returns = self._get_returns()
        prices = self._get_prices()
        market_returns = returns.mean(axis=1)

        # STAGE 1
        if verbose:
            print("\n[Stage 1] Conviction Scoring")
            print("-" * 50)
        scorer = ConvictionScorer()
        scores = scorer.score_universe(returns, market_returns=market_returns,
                                       overrides=self.conviction_overrides)
        selected = scorer.select_top(scores, n=self.max_positions,
                                     threshold=self.conviction_threshold)
        if verbose:
            print(f"  Universe: {len(self.tickers)} | Selected: {len(selected)}")
            for t, s in selected.items():
                print(f"    {t:6s}  score={s:.3f}")

        # STAGE 2
        if verbose:
            print(f"\n[Stage 2] Hedge Overlay (spreads+collars enabled)")
            print("-" * 50)
        
        hedged_blocks = []
        hedge_diagnostics = []
        for ticker in selected.index:
            current_price = prices[ticker].iloc[-1]
            position_capital = self.total_capital / len(selected)
            shares = max(100, int(position_capital / current_price / 100) * 100)  # Round to 100s
            
            asset_info = self.data.UNIVERSE.get(ticker, (AssetClass.US_EQUITY, 'other', 0, 0.3, 1.0))
            equity = EquityPosition(
                ticker=ticker, asset_class=asset_info[0],
                shares=shares, entry_price=current_price * 0.95,
                current_price=current_price,
                conviction_score=selected[ticker],
            )

            if self.enable_hedging:
                chain = self.data.generate_options_chain(ticker, current_price, expiry_days=45)
                solver = HedgeKnapsackSolver(equity, chain,
                                             budget_pct=self.hedge_budget_pct,
                                             delta_tolerance=self.delta_tolerance)
                diag = solver.diagnostics()
                hedge_diagnostics.append(diag)
                
                block = build_hedged_block(
                    equity=equity, chain=chain,
                    returns=returns[ticker], market_returns=market_returns,
                    hedge_params={'budget_pct': self.hedge_budget_pct,
                                  'delta_tolerance': self.delta_tolerance},
                )
            else:
                block = HedgedBlock(ticker=ticker, asset_class=asset_info[0],
                                    conviction_score=selected[ticker],
                                    equity=equity, hedge=None)
                block.set_returns(returns[ticker])

            hedged_blocks.append(block)
            
            if verbose:
                status = "HEDGED" if block.is_hedged else "UNHEDGED"
                struct = ""
                if block.is_hedged:
                    struct = f" [{block.hedge.structure.value}]"
                    n_legs = len(block.hedge.contracts)
                    struct += f" {n_legs}legs"
                print(f"  {ticker:6s}  {status:10s}{struct:20s}  "
                      f"Δ={block.net_delta:+8.1f} ({block.hedge_ratio:.0%} residual)  "
                      f"cost={block.annualized_hedge_cost_bps:.0f}bps/yr  "
                      f"notional=${equity.notional:,.0f}")

        # STAGE 3
        if verbose:
            print(f"\n[Stage 3] Constrained HRP Allocation")
            print("-" * 50)

        block_returns = pd.DataFrame({b.ticker: b.returns_series() for b in hedged_blocks})
        block_returns = block_returns.dropna()

        block_constraints = {}
        for b in hedged_blocks:
            if b.ticker in self.constraints:
                block_constraints[b.ticker] = self.constraints[b.ticker]
            else:
                block_constraints[b.ticker] = (0.02, 0.35)

        hrp = ConstrainedHRP(returns=block_returns, constraints=block_constraints,
                             linkage_method=self.linkage_method)
        result = hrp.allocate()

        if verbose:
            print(f"  Violations: {len(result.constraint_violations)}")
            for t in result.weights.sort_values(ascending=False).index:
                w = result.weights[t]
                if w > 0.005:
                    print(f"    {t:6s}  {w:.1%}")

        portfolio = Portfolio(blocks=hedged_blocks, weights=result.weights,
                              timestamp=pd.Timestamp.now())

        if verbose:
            print(f"\n{'=' * 70}")
            print(f"  PORTFOLIO SUMMARY")
            print(f"{'=' * 70}")
            print(portfolio.summary().to_string(index=False))
            print(f"\n  Capital: ${self.total_capital:,.0f}")
            print(f"  Weighted Conviction: {portfolio.weighted_conviction:.3f}")
            print(f"  Avg Hedge Ratio: {portfolio.avg_hedge_ratio:.1%}")
            
            hedged_count = sum(1 for b in hedged_blocks if b.is_hedged)
            print(f"  Positions hedged: {hedged_count}/{len(hedged_blocks)}")

        return portfolio, hedge_diagnostics

    def _get_returns(self):
        if self._returns is not None:
            return self._returns
        return self.data.generate_returns(self.tickers)

    def _get_prices(self):
        if self._prices is not None:
            return self._prices
        self._prices = self.data.generate_prices(self.tickers)
        return self._prices
