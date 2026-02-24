"""
Market data layer — redesigned for options-viable universe at $50k scale.

Universe selected for: OPTIONS LIQUIDITY, price range $5-90 (meaningful
share counts), cross-sector diversity for HRP clustering.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from ..core import AssetClass, OptionType, OptionContract


class SyntheticMarketData:

    UNIVERSE = {
        # HIGH-CONVICTION GROWTH (tactical sleeve)
        'SOFI':  (AssetClass.US_EQUITY, 'fintech',       0.18, 0.52, 1.4),
        'PLTR':  (AssetClass.US_EQUITY, 'defense_tech',   0.22, 0.55, 1.5),
        'RIVN':  (AssetClass.US_EQUITY, 'ev',             0.10, 0.65, 1.6),
        'NIO':   (AssetClass.US_EQUITY, 'ev',             0.05, 0.60, 1.5),
        'MARA':  (AssetClass.US_EQUITY, 'crypto_proxy',   0.25, 0.80, 1.8),
        # CORE VALUE / MODERATE BETA
        'F':     (AssetClass.US_EQUITY, 'auto',           0.04, 0.32, 1.1),
        'BAC':   (AssetClass.US_EQUITY, 'financials',     0.06, 0.28, 1.1),
        'PFE':   (AssetClass.US_EQUITY, 'pharma',         0.02, 0.28, 0.7),
        'T':     (AssetClass.US_EQUITY, 'telecom',        0.03, 0.22, 0.6),
        'INTC':  (AssetClass.US_EQUITY, 'semis',          0.08, 0.42, 1.2),
        # STRUCTURAL DIVERSIFIERS
        'SLV':   (AssetClass.COMMODITY, 'precious',       0.06, 0.25, 0.1),
        'GLD':   (AssetClass.COMMODITY, 'precious',       0.05, 0.16, 0.05),
        'TLT':   (AssetClass.FIXED_INCOME, 'duration',    0.02, 0.15, -0.3),
        'XLE':   (AssetClass.US_EQUITY, 'energy',         0.04, 0.26, 0.9),
        'EWZ':   (AssetClass.INTL_EQUITY, 'em_equity',    0.06, 0.30, 0.8),
    }

    SECTOR_CORRELATIONS = {
        'fintech': 0.35, 'defense_tech': 0.30, 'ev': 0.55,
        'crypto_proxy': 0.20, 'auto': 0.35, 'financials': 0.40,
        'pharma': 0.25, 'telecom': 0.20, 'semis': 0.40,
        'precious': 0.50, 'duration': 0.10, 'energy': 0.35,
        'em_equity': 0.30,
    }

    INITIAL_PRICES = {
        'SOFI': 14.0, 'PLTR': 24.0, 'RIVN': 14.0, 'NIO': 6.0, 'MARA': 22.0,
        'F': 11.0, 'BAC': 38.0, 'PFE': 27.0, 'T': 22.0, 'INTC': 22.0,
        'SLV': 28.0, 'GLD': 58.0, 'TLT': 90.0, 'XLE': 85.0, 'EWZ': 28.0,
    }

    def __init__(self, seed=42):
        self.rng = np.random.RandomState(seed)

    def generate_returns(self, tickers=None, n_days=756):
        if tickers is None:
            tickers = list(self.UNIVERSE.keys())
        sectors = list(set(self.UNIVERSE[t][1] for t in tickers))
        market_returns = self.rng.normal(0.08 / 252, 0.16 / np.sqrt(252), n_days)
        sector_returns = {s: self.rng.normal(0, 0.10 / np.sqrt(252), n_days) for s in sectors}

        returns = np.zeros((n_days, len(tickers)))
        for i, ticker in enumerate(tickers):
            _, sector, mu, vol, beta = self.UNIVERSE[ticker]
            daily_vol = vol / np.sqrt(252)
            mkt_comp = beta * 0.16 / np.sqrt(252)
            sec_comp = self.SECTOR_CORRELATIONS[sector] * 0.10 / np.sqrt(252)
            idio_vol = np.sqrt(max(1e-8, daily_vol**2 - mkt_comp**2 - sec_comp**2))
            returns[:, i] = (
                beta * market_returns
                + self.SECTOR_CORRELATIONS[sector] * sector_returns[sector]
                + self.rng.normal(0, idio_vol, n_days)
                + (mu - 0.08 * beta) / 252
            )
        dates = pd.bdate_range(end=pd.Timestamp('2025-01-31'), periods=n_days)
        return pd.DataFrame(returns, index=dates, columns=tickers)

    def generate_prices(self, tickers=None, n_days=756):
        returns = self.generate_returns(tickers, n_days)
        prices = pd.DataFrame(index=returns.index, columns=returns.columns, dtype=float)
        for ticker in returns.columns:
            p0 = self.INITIAL_PRICES.get(ticker, 50.0)
            prices[ticker] = p0 * np.cumprod(1 + returns[ticker].values)
        return prices

    def generate_options_chain(self, ticker, spot_price, expiry_days=45, n_strikes=20):
        if ticker not in self.UNIVERSE:
            raise ValueError(f"Unknown ticker: {ticker}")
        _, _, _, base_vol, _ = self.UNIVERSE[ticker]
        r = 0.045
        T = expiry_days / 365.0

        # Dense strikes near ATM
        strikes = set()
        for pct in np.arange(-0.08, 0.09, 0.02):
            strikes.add(max(1, round(spot_price * (1 + pct))))
        for pct in np.arange(-0.20, -0.08, 0.04):
            strikes.add(max(1, round(spot_price * (1 + pct))))
        for pct in np.arange(0.10, 0.21, 0.04):
            strikes.add(max(1, round(spot_price * (1 + pct))))
        for pct in np.arange(-0.35, -0.20, 0.05):
            strikes.add(max(1, round(spot_price * (1 + pct))))
        strikes = sorted(s for s in strikes if s > 0)

        chain = []
        for strike in strikes:
            moneyness = strike / spot_price
            for opt_type in [OptionType.PUT, OptionType.CALL]:
                if opt_type == OptionType.PUT:
                    iv = base_vol * (1 + 0.35 * max(0, 1 - moneyness))
                else:
                    iv = base_vol * (1 + 0.10 * max(0, moneyness - 1))
                iv *= (1 + self.rng.normal(0, 0.015))
                iv = max(0.05, iv)

                d1 = (np.log(spot_price / strike) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
                d2 = d1 - iv * np.sqrt(T)

                if opt_type == OptionType.CALL:
                    price = spot_price * norm.cdf(d1) - strike * np.exp(-r * T) * norm.cdf(d2)
                    delta = norm.cdf(d1)
                else:
                    price = strike * np.exp(-r * T) * norm.cdf(-d2) - spot_price * norm.cdf(-d1)
                    delta = norm.cdf(d1) - 1

                gamma = norm.pdf(d1) / (spot_price * iv * np.sqrt(T))
                theta = (-(spot_price * norm.pdf(d1) * iv) / (2 * np.sqrt(T))
                         - r * strike * np.exp(-r * T) * (
                             norm.cdf(d2) if opt_type == OptionType.CALL else norm.cdf(-d2)
                         )) / 365
                vega = spot_price * norm.pdf(d1) * np.sqrt(T) / 100

                otm_factor = abs(moneyness - 1.0)
                spread_pct = 0.02 + 0.12 * otm_factor + self.rng.exponential(0.01)
                spread_pct = min(spread_pct, 0.30)
                mid = max(price, 0.01)
                half_spread = mid * spread_pct / 2
                bid = max(0.01, mid - half_spread)
                ask = mid + half_spread

                base_oi = int(15000 * np.exp(-8 * otm_factor**2))
                oi = max(50, base_oi + int(self.rng.normal(0, max(1, base_oi * 0.15))))
                vol_traded = max(0, int(oi * 0.15 * (1 + self.rng.exponential(0.3))))

                chain.append(OptionContract(
                    ticker=ticker, option_type=opt_type, strike=strike,
                    expiry_days=expiry_days, premium=mid, bid=bid, ask=ask,
                    implied_vol=iv, open_interest=oi, volume=vol_traded,
                    delta=delta, gamma=gamma, theta=theta, vega=vega,
                ))
        return chain
