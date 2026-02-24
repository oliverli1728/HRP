"""
Stage 1: Conviction-based security selection.
Multi-factor quantitative scoring (placeholder for LLM-RAG pipeline).
"""

import numpy as np
import pandas as pd
from typing import Optional


class ConvictionScorer:
    def __init__(self,
                 momentum_weight=0.30, sharpe_weight=0.25,
                 idio_vol_weight=0.25, mean_reversion_weight=0.20,
                 lookback_momentum=126, lookback_long_momentum=252,
                 lookback_vol=63):
        self.weights = {
            'momentum': momentum_weight, 'sharpe': sharpe_weight,
            'idio_vol': idio_vol_weight, 'mean_reversion': mean_reversion_weight,
        }
        self.lookback_momentum = lookback_momentum
        self.lookback_long_momentum = lookback_long_momentum
        self.lookback_vol = lookback_vol

    def score_universe(self, returns, market_returns=None, overrides=None):
        if market_returns is None:
            market_returns = returns.mean(axis=1)

        scores = pd.DataFrame(index=returns.columns)

        # Momentum
        mom_6m = returns.iloc[-self.lookback_momentum:].sum()
        mom_12m = returns.iloc[-self.lookback_long_momentum:].sum() if len(returns) >= self.lookback_long_momentum else mom_6m
        scores['momentum'] = self._rank_normalize(0.6 * mom_6m + 0.4 * mom_12m)

        # Sharpe proxy
        recent = returns.iloc[-self.lookback_vol:]
        sharpe_raw = recent.mean() / recent.std().replace(0, np.nan)
        scores['sharpe'] = self._rank_normalize(sharpe_raw.fillna(0))

        # Idiosyncratic vol ratio
        idio_ratio = pd.Series(index=returns.columns, dtype=float)
        mkt = market_returns.iloc[-self.lookback_vol:]
        for ticker in returns.columns:
            stock = returns[ticker].iloc[-self.lookback_vol:]
            beta = np.cov(stock, mkt)[0, 1] / np.var(mkt) if np.var(mkt) > 0 else 0
            residual = stock - beta * mkt
            total_var = np.var(stock)
            idio_ratio[ticker] = np.var(residual) / total_var if total_var > 0 else 0.5
        scores['idio_vol'] = self._rank_normalize(idio_ratio)

        # Mean reversion
        cumulative = (1 + returns).cumprod()
        rolling_mean = cumulative.rolling(self.lookback_vol).mean().iloc[-1]
        current = cumulative.iloc[-1]
        rolling_std = cumulative.rolling(self.lookback_vol).std().iloc[-1]
        z_score = -(current - rolling_mean) / rolling_std.replace(0, np.nan)
        scores['mean_reversion'] = self._rank_normalize(z_score.fillna(0))

        composite = sum(self.weights[f] * scores[f] for f in self.weights)

        if overrides:
            for ticker, override_score in overrides.items():
                if ticker in composite.index:
                    composite[ticker] = 0.6 * override_score + 0.4 * composite[ticker]

        composite = self._min_max_normalize(composite)
        composite.name = 'conviction_score'
        return composite

    @staticmethod
    def _rank_normalize(series):
        return series.rank(pct=True)

    @staticmethod
    def _min_max_normalize(series):
        mn, mx = series.min(), series.max()
        if mx - mn < 1e-10:
            return pd.Series(0.5, index=series.index)
        return (series - mn) / (mx - mn)

    def select_top(self, scores, n=None, threshold=0.5):
        if n is not None:
            return scores.nlargest(n)
        return scores[scores >= threshold].sort_values(ascending=False)
