"""
Backtesting Engine
==================

Provides:
1. Rolling-window backtest with periodic rebalancing
2. Portfolio performance metrics (Sharpe, Sortino, max drawdown, etc.)
3. Comparison framework for multiple strategies
"""

import numpy as np
import pandas as pd
from typing import Optional, Callable
from dataclasses import dataclass


@dataclass
class BacktestResult:
    """Complete backtest output for one strategy."""
    strategy_name: str
    returns: pd.Series           # Daily portfolio returns
    cumulative_returns: pd.Series
    weights_history: pd.DataFrame  # Weights at each rebalance
    turnover: pd.Series           # Turnover at each rebalance
    metrics: dict                 # Performance metrics


class BacktestEngine:
    """
    Rolling-window backtest engine.
    
    At each rebalance date:
    1. Look back over `lookback` days of returns
    2. Run the allocation strategy
    3. Hold weights until next rebalance
    4. Compute portfolio returns between rebalances
    """
    
    def __init__(self,
                 returns: pd.DataFrame,
                 lookback: int = 252,
                 rebalance_freq: int = 21,  # Monthly
                 transaction_cost_bps: float = 10,
                 ):
        self.returns = returns
        self.lookback = lookback
        self.rebalance_freq = rebalance_freq
        self.tc_bps = transaction_cost_bps

    def run(self,
            strategy_fn: Callable[[pd.DataFrame], pd.Series],
            strategy_name: str = "Strategy",
            ) -> BacktestResult:
        """
        Run backtest for a given allocation strategy.
        
        Args:
            strategy_fn: Function that takes a returns DataFrame (lookback window)
                        and returns a weights Series.
            strategy_name: Label for this strategy.
        
        Returns:
            BacktestResult with full performance data.
        """
        dates = self.returns.index
        tickers = list(self.returns.columns)
        n_dates = len(dates)
        
        # Start after lookback period
        start_idx = self.lookback
        
        portfolio_returns = []
        portfolio_dates = []
        weights_history = []
        turnover_list = []
        
        current_weights = pd.Series(0, index=tickers, dtype=float)
        
        for t in range(start_idx, n_dates):
            # Check if rebalance day
            periods_since_start = t - start_idx
            is_rebalance = (periods_since_start % self.rebalance_freq == 0)
            
            if is_rebalance:
                # Lookback window
                window = self.returns.iloc[t - self.lookback:t]
                
                try:
                    new_weights = strategy_fn(window)
                    new_weights = new_weights.reindex(tickers).fillna(0)
                    
                    # Compute turnover
                    turn = (new_weights - current_weights).abs().sum() / 2
                    turnover_list.append(turn)
                    
                    # Transaction costs
                    tc = turn * self.tc_bps / 10000
                    
                    current_weights = new_weights
                    weights_history.append(new_weights.copy())
                    
                except Exception as e:
                    # If strategy fails, hold previous weights
                    tc = 0
                    turnover_list.append(0)
            else:
                tc = 0
            
            # Daily portfolio return
            daily_asset_returns = self.returns.iloc[t]
            port_return = (current_weights * daily_asset_returns).sum() - tc
            
            portfolio_returns.append(port_return)
            portfolio_dates.append(dates[t])
            
            # Drift weights (for next day, before rebalance)
            # w_t+1 = w_t * (1 + r_t) / sum(w_t * (1 + r_t))
            drifted = current_weights * (1 + daily_asset_returns)
            total = drifted.sum()
            if total > 0:
                current_weights = drifted / total
        
        # Build results
        port_returns = pd.Series(portfolio_returns, index=portfolio_dates, name=strategy_name)
        cum_returns = (1 + port_returns).cumprod()
        
        if weights_history:
            weights_df = pd.DataFrame(weights_history)
        else:
            weights_df = pd.DataFrame()
        
        turnover_series = pd.Series(turnover_list, name='turnover')
        
        metrics = compute_metrics(port_returns, self.rebalance_freq)
        
        return BacktestResult(
            strategy_name=strategy_name,
            returns=port_returns,
            cumulative_returns=cum_returns,
            weights_history=weights_df,
            turnover=turnover_series,
            metrics=metrics,
        )


def compute_metrics(returns: pd.Series, rebalance_freq: int = 21) -> dict:
    """Compute comprehensive portfolio performance metrics."""
    
    if len(returns) == 0:
        return {}
    
    ann_factor = 252
    n_years = len(returns) / ann_factor
    
    # Returns
    total_return = (1 + returns).prod() - 1
    ann_return = (1 + total_return) ** (1 / max(n_years, 0.01)) - 1
    
    # Volatility
    ann_vol = returns.std() * np.sqrt(ann_factor)
    downside_returns = returns[returns < 0]
    downside_vol = downside_returns.std() * np.sqrt(ann_factor) if len(downside_returns) > 0 else 0
    
    # Ratios
    rf_daily = 0.045 / ann_factor  # Assume 4.5% risk-free
    excess_returns = returns - rf_daily
    sharpe = excess_returns.mean() / returns.std() * np.sqrt(ann_factor) if returns.std() > 0 else 0
    sortino = (returns.mean() - rf_daily) / downside_vol * np.sqrt(ann_factor) if downside_vol > 0 else 0
    
    # Drawdown
    cum = (1 + returns).cumprod()
    running_max = cum.cummax()
    drawdown = cum / running_max - 1
    max_dd = drawdown.min()
    
    # Calmar ratio
    calmar = ann_return / abs(max_dd) if abs(max_dd) > 0 else 0
    
    # Tail metrics
    var_95 = returns.quantile(0.05)
    cvar_95 = returns[returns <= var_95].mean() if len(returns[returns <= var_95]) > 0 else var_95
    
    # Hit rate
    hit_rate = (returns > 0).mean()
    
    # Skewness & kurtosis
    skew = returns.skew()
    kurt = returns.kurtosis()
    
    return {
        'Total Return': f"{total_return:.2%}",
        'Annualized Return': f"{ann_return:.2%}",
        'Annualized Volatility': f"{ann_vol:.2%}",
        'Sharpe Ratio': f"{sharpe:.3f}",
        'Sortino Ratio': f"{sortino:.3f}",
        'Max Drawdown': f"{max_dd:.2%}",
        'Calmar Ratio': f"{calmar:.3f}",
        'VaR (95%)': f"{var_95:.4f}",
        'CVaR (95%)': f"{cvar_95:.4f}",
        'Hit Rate': f"{hit_rate:.2%}",
        'Skewness': f"{skew:.3f}",
        'Kurtosis': f"{kurt:.3f}",
        'Daily Observations': len(returns),
        'Years': f"{n_years:.1f}",
    }


def compare_strategies(results: list[BacktestResult]) -> pd.DataFrame:
    """Build a comparison table across multiple strategies."""
    rows = {}
    for r in results:
        rows[r.strategy_name] = r.metrics
    
    df = pd.DataFrame(rows).T
    return df
