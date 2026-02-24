"""Core data structures shared across all stages."""

from dataclasses import dataclass, field
from enum import Enum
import numpy as np
import pandas as pd
from typing import Optional


class AssetClass(Enum):
    US_EQUITY = "us_equity"
    INTL_EQUITY = "intl_equity"
    FIXED_INCOME = "fixed_income"
    COMMODITY = "commodity"
    CRYPTO = "crypto"
    ALTERNATIVES = "alternatives"


class OptionType(Enum):
    CALL = "call"
    PUT = "put"


class HedgeStructure(Enum):
    SINGLE_PUT = "single_put"
    PUT_SPREAD = "put_spread"
    COLLAR = "collar"
    CUSTOM = "custom"


@dataclass
class EquityPosition:
    ticker: str
    asset_class: AssetClass
    shares: int
    entry_price: float
    current_price: float
    conviction_score: float

    @property
    def notional(self) -> float:
        return self.shares * self.current_price

    @property
    def delta(self) -> float:
        return float(self.shares)


@dataclass
class OptionContract:
    ticker: str
    option_type: OptionType
    strike: float
    expiry_days: int
    premium: float
    bid: float
    ask: float
    implied_vol: float
    open_interest: int
    volume: int
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0

    @property
    def spread_pct(self) -> float:
        mid = (self.bid + self.ask) / 2
        if mid <= 0:
            return float('inf')
        return (self.ask - self.bid) / mid

    @property
    def contract_delta(self) -> float:
        return self.delta * 100

    @property
    def contract_cost(self) -> float:
        return self.ask * 100


@dataclass
class HedgePosition:
    contracts: list
    quantities: list
    structure: HedgeStructure

    @property
    def net_delta(self) -> float:
        return sum(c.contract_delta * q for c, q in zip(self.contracts, self.quantities))

    @property
    def net_gamma(self) -> float:
        return sum(c.gamma * 100 * q for c, q in zip(self.contracts, self.quantities))

    @property
    def net_theta(self) -> float:
        return sum(c.theta * 100 * q for c, q in zip(self.contracts, self.quantities))

    @property
    def net_vega(self) -> float:
        return sum(c.vega * 100 * q for c, q in zip(self.contracts, self.quantities))

    @property
    def total_cost(self) -> float:
        return sum(c.premium * 100 * q for c, q in zip(self.contracts, self.quantities))

    @property
    def daily_carry_cost(self) -> float:
        theta_cost = abs(self.net_theta)
        avg_dte = np.mean([c.expiry_days for c in self.contracts])
        if avg_dte > 0:
            spread_cost = sum(
                (c.ask - c.bid) * 50 * abs(q) / avg_dte
                for c, q in zip(self.contracts, self.quantities)
            )
        else:
            spread_cost = 0.0
        return theta_cost + spread_cost


@dataclass
class HedgedBlock:
    ticker: str
    asset_class: AssetClass
    conviction_score: float
    equity: EquityPosition
    hedge: Optional[HedgePosition] = None
    _returns: Optional[pd.Series] = field(default=None, repr=False)

    @property
    def is_hedged(self) -> bool:
        return self.hedge is not None

    @property
    def net_delta(self) -> float:
        eq_delta = self.equity.delta
        hedge_delta = self.hedge.net_delta if self.hedge else 0.0
        return eq_delta + hedge_delta

    @property
    def hedge_ratio(self) -> float:
        if self.equity.delta == 0:
            return 0.0
        return abs(self.net_delta) / abs(self.equity.delta)

    @property
    def notional(self) -> float:
        return self.equity.notional

    @property
    def daily_hedge_cost_bps(self) -> float:
        if not self.hedge or self.notional == 0:
            return 0.0
        daily_cost = self.hedge.daily_carry_cost
        return (daily_cost / self.notional) * 10000

    @property
    def annualized_hedge_cost_bps(self) -> float:
        return self.daily_hedge_cost_bps * 252

    def returns_series(self) -> pd.Series:
        if self._returns is not None:
            return self._returns
        raise ValueError(f"Return series not computed for {self.ticker}")

    def set_returns(self, returns: pd.Series):
        self._returns = returns

    @property
    def net_greeks(self) -> dict:
        if not self.hedge:
            return {'delta': self.equity.delta, 'gamma': 0.0, 'theta': 0.0, 'vega': 0.0}
        return {
            'delta': self.net_delta,
            'gamma': self.hedge.net_gamma,
            'theta': self.hedge.net_theta,
            'vega': self.hedge.net_vega,
        }


@dataclass
class Portfolio:
    blocks: list
    weights: pd.Series
    timestamp: Optional[pd.Timestamp] = None

    @property
    def total_notional(self) -> float:
        return sum(b.notional * self.weights.get(b.ticker, 0) for b in self.blocks)

    @property
    def weighted_conviction(self) -> float:
        return sum(b.conviction_score * self.weights.get(b.ticker, 0) for b in self.blocks)

    @property
    def avg_hedge_ratio(self) -> float:
        total_w = 0
        weighted_hr = 0
        for b in self.blocks:
            w = self.weights.get(b.ticker, 0)
            weighted_hr += b.hedge_ratio * w
            total_w += w
        return weighted_hr / total_w if total_w > 0 else 0.0

    def summary(self) -> pd.DataFrame:
        rows = []
        for b in self.blocks:
            w = self.weights.get(b.ticker, 0)
            rows.append({
                'Ticker': b.ticker,
                'Asset Class': b.asset_class.value,
                'Weight': f"{w:.2%}",
                'Conviction': f"{b.conviction_score:.2f}",
                'Net Delta': f"{b.net_delta:.1f}",
                'Hedge Ratio': f"{b.hedge_ratio:.2%}",
                'Hedge Cost (bps/yr)': f"{b.annualized_hedge_cost_bps:.0f}",
                'Hedged': 'Y' if b.is_hedged else 'N',
            })
        return pd.DataFrame(rows)
