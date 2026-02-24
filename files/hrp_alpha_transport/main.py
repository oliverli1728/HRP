#!/usr/bin/env python3
"""
HRP Alpha Transport v2 — Full Pipeline + Backtest + Charts
"""

import sys
sys.path.insert(0, '/home/claude')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
import warnings
warnings.filterwarnings('ignore')

from hrp_alpha_transport.core import AssetClass, EquityPosition
from hrp_alpha_transport.data.market_data import SyntheticMarketData
from hrp_alpha_transport.stage1_selection.scoring import ConvictionScorer
from hrp_alpha_transport.stage2_hedging.knapsack_solver import HedgeKnapsackSolver, build_hedged_block
from hrp_alpha_transport.stage3_allocation.constrained_hrp import (
    ConstrainedHRP, StandardHRP, EqualWeight, InverseVariance, MinimumVariance
)
from hrp_alpha_transport.backtest.engine import BacktestEngine, compare_strategies
from hrp_alpha_transport.orchestrator import PortfolioOrchestrator


def run_full_pipeline():
    """Run the 3-stage pipeline with the options-liquid universe."""
    
    overrides = {
        'PLTR': 0.90,  'SOFI': 0.85, 'MARA': 0.80,
        'RIVN': 0.70,  'INTC': 0.65,
    }
    
    constraints = {
        'PLTR': (0.05, 0.20), 'SOFI': (0.05, 0.20), 'MARA': (0.03, 0.15),
        'TLT':  (0.05, 0.25), 'GLD':  (0.03, 0.15), 'SLV':  (0.02, 0.10),
    }
    
    orch = PortfolioOrchestrator(
        conviction_overrides=overrides,
        constraints=constraints,
        conviction_threshold=0.30,
        max_positions=10,
        hedge_budget_pct=0.08,
        enable_hedging=True,
        total_capital=50000,
        linkage_method='single',
        seed=42,
    )
    
    portfolio, hedge_diag = orch.run(verbose=True)
    
    # Print hedge structure details
    print(f"\n{'=' * 70}")
    print(f"  HEDGE STRUCTURE DETAILS")
    print(f"{'=' * 70}")
    for d in hedge_diag:
        print(f"\n  {d['equity_ticker']}  (notional={d['equity_notional']}, budget={d['hedge_budget']})")
        print(f"    Candidates: {d['total_candidates']} total — {d['candidates_by_type']}")
        if d['top_5']:
            for c in d['top_5'][:3]:
                print(f"      {c['type']:12s} {c['desc']:40s} eff={c['eff']}")
    
    return portfolio


def run_backtest():
    """5-strategy backtest comparison."""
    print(f"\n\n{'=' * 70}")
    print(f"  BACKTEST COMPARISON (2-year rolling)")
    print(f"{'=' * 70}")
    
    data = SyntheticMarketData(seed=42)
    returns = data.generate_returns(n_days=756)
    
    # Build hedged returns (beta-stripped)
    market = returns.mean(axis=1)
    hedged_returns = pd.DataFrame(index=returns.index, columns=returns.columns, dtype=float)
    for t in returns.columns:
        stock = returns[t]
        beta = np.cov(stock, market)[0, 1] / np.var(market) if np.var(market) > 0 else 0
        hedged_returns[t] = stock - beta * market - 0.02 / 252  # 2% hedge cost assumption
    
    constraints = {t: (0.02, 0.30) for t in returns.columns}
    
    def constrained_hrp_hedged(window):
        hw = hedged_returns.loc[window.index]
        return ConstrainedHRP(hw, constraints=constraints, linkage_method='single').allocate().weights
    
    def standard_hrp(window):
        return StandardHRP(window, linkage_method='single').allocate().weights
    
    def equal_weight(window):
        return EqualWeight(window).allocate().weights
    
    def inverse_var(window):
        return InverseVariance(window).allocate().weights
    
    def min_var(window):
        return MinimumVariance(window).allocate().weights
    
    engine = BacktestEngine(returns=returns, lookback=252, rebalance_freq=21, transaction_cost_bps=10)
    
    strategies = [
        (constrained_hrp_hedged, "HRP+Hedged (Ours)"),
        (standard_hrp, "Standard HRP"),
        (equal_weight, "Equal Weight"),
        (inverse_var, "Inverse Variance"),
        (min_var, "Min Variance (Markowitz)"),
    ]
    
    results = []
    for fn, name in strategies:
        print(f"\n  Running: {name}...")
        r = engine.run(fn, name)
        results.append(r)
        print(f"    Sharpe={r.metrics['Sharpe Ratio']}  MaxDD={r.metrics['Max Drawdown']}  "
              f"Return={r.metrics['Annualized Return']}  Vol={r.metrics['Annualized Volatility']}")
    
    comparison = compare_strategies(results)
    print(f"\n{'=' * 70}")
    print(comparison.to_string())
    return results, comparison


def generate_all_charts(results, comparison):
    """Generate comprehensive charts."""
    
    colors = ['#2563EB', '#DC2626', '#059669', '#D97706', '#7C3AED']
    
    # ---- CHART 1: Main performance dashboard ----
    fig = plt.figure(figsize=(20, 24))
    gs = gridspec.GridSpec(4, 2, hspace=0.35, wspace=0.25,
                          left=0.08, right=0.95, top=0.95, bottom=0.04)
    
    # Cumulative returns
    ax1 = fig.add_subplot(gs[0, :])
    for i, r in enumerate(results):
        lw = 2.5 if i == 0 else 1.2
        ax1.plot(r.cumulative_returns.index, r.cumulative_returns.values,
                label=r.strategy_name, color=colors[i], linewidth=lw,
                alpha=1.0 if i == 0 else 0.65)
    ax1.set_title('Cumulative Performance Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Growth of $1')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    
    # Rolling Sharpe
    ax2 = fig.add_subplot(gs[1, 0])
    for i, r in enumerate(results):
        rs = (r.returns.rolling(63).mean() / r.returns.rolling(63).std() * np.sqrt(252)).dropna()
        ax2.plot(rs.index, rs.values, label=r.strategy_name, color=colors[i],
                linewidth=1.5 if i == 0 else 0.9, alpha=0.9 if i == 0 else 0.5)
    ax2.set_title('Rolling 3M Sharpe Ratio', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=7); ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    # Drawdown
    ax3 = fig.add_subplot(gs[1, 1])
    for i, r in enumerate(results):
        dd = r.cumulative_returns / r.cumulative_returns.cummax() - 1
        ax3.fill_between(dd.index, dd.values, 0, alpha=0.25 if i == 0 else 0.1,
                        color=colors[i], label=r.strategy_name)
        ax3.plot(dd.index, dd.values, color=colors[i], linewidth=1 if i == 0 else 0.5)
    ax3.set_title('Drawdown', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=7, loc='lower left'); ax3.grid(True, alpha=0.3)
    ax3.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.0%}'))
    
    # Return distributions
    ax4 = fig.add_subplot(gs[2, 0])
    for i, r in enumerate(results):
        ax4.hist(r.returns.values, bins=50, alpha=0.35, color=colors[i],
                label=r.strategy_name, density=True)
    ax4.set_title('Return Distribution', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Daily Return'); ax4.legend(fontsize=7); ax4.grid(True, alpha=0.3)
    
    # Rolling vol
    ax5 = fig.add_subplot(gs[2, 1])
    for i, r in enumerate(results):
        rv = (r.returns.rolling(63).std() * np.sqrt(252)).dropna()
        ax5.plot(rv.index, rv.values, label=r.strategy_name, color=colors[i],
                linewidth=1.5 if i == 0 else 0.9)
    ax5.set_title('Rolling 3M Volatility', fontsize=12, fontweight='bold')
    ax5.legend(fontsize=7); ax5.grid(True, alpha=0.3)
    ax5.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.0%}'))
    
    # Metrics bars
    ax6 = fig.add_subplot(gs[3, 0])
    metrics_to_plot = ['Sharpe Ratio', 'Sortino Ratio', 'Calmar Ratio']
    x = np.arange(len(metrics_to_plot))
    width = 0.15
    for i, r in enumerate(results):
        vals = [float(r.metrics[m]) for m in metrics_to_plot]
        ax6.bar(x + i * width, vals, width, label=r.strategy_name, color=colors[i], alpha=0.8)
    ax6.set_xticks(x + width * 2)
    ax6.set_xticklabels(metrics_to_plot, fontsize=9)
    ax6.set_title('Risk-Adjusted Metrics', fontsize=12, fontweight='bold')
    ax6.legend(fontsize=7); ax6.grid(True, alpha=0.3, axis='y')
    
    # Final weights
    ax7 = fig.add_subplot(gs[3, 1])
    if not results[0].weights_history.empty:
        fw = results[0].weights_history.iloc[-1]
        fw = fw[fw > 0.01].sort_values(ascending=True)
        bars = ax7.barh(range(len(fw)), fw.values, color='#2563EB', alpha=0.8)
        ax7.set_yticks(range(len(fw))); ax7.set_yticklabels(fw.index, fontsize=9)
        ax7.set_title('HRP+Hedged Weights (Final)', fontsize=12, fontweight='bold')
        ax7.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.0%}'))
        ax7.grid(True, alpha=0.3, axis='x')
        for bar, val in zip(bars, fw.values):
            ax7.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                    f'{val:.1%}', va='center', fontsize=8)
    
    plt.savefig('/home/claude/performance_charts.png', dpi=150, bbox_inches='tight',
                facecolor='white')
    plt.close()
    
    # ---- CHART 2: Correlation heatmaps ----
    data = SyntheticMarketData(seed=42)
    returns = data.generate_returns()
    corr = returns.corr()
    market = returns.mean(axis=1)
    hedged = pd.DataFrame(index=returns.index, columns=returns.columns, dtype=float)
    for t in returns.columns:
        beta = np.cov(returns[t], market)[0, 1] / np.var(market)
        hedged[t] = returns[t] - beta * market
    hedged_corr = hedged.corr()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    im1 = ax1.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax1.set_xticks(range(len(corr))); ax1.set_xticklabels(corr.columns, rotation=45, ha='right', fontsize=8)
    ax1.set_yticks(range(len(corr))); ax1.set_yticklabels(corr.index, fontsize=8)
    ax1.set_title('Raw Correlations', fontsize=12, fontweight='bold')
    plt.colorbar(im1, ax=ax1, shrink=0.8)
    
    im2 = ax2.imshow(hedged_corr.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax2.set_xticks(range(len(hedged_corr))); ax2.set_xticklabels(hedged_corr.columns, rotation=45, ha='right', fontsize=8)
    ax2.set_yticks(range(len(hedged_corr))); ax2.set_yticklabels(hedged_corr.index, fontsize=8)
    ax2.set_title('After Beta Stripping', fontsize=12, fontweight='bold')
    plt.colorbar(im2, ax=ax2, shrink=0.8)
    
    raw_eig = np.linalg.eigvalsh(corr.values)
    hedged_eig = np.linalg.eigvalsh(hedged_corr.values)
    raw_cond = max(abs(raw_eig)) / max(min(abs(raw_eig[raw_eig != 0])), 1e-10)
    hedged_cond = max(abs(hedged_eig)) / max(min(abs(hedged_eig[hedged_eig != 0])), 1e-10)
    fig.suptitle(f'Correlation Structure: Raw κ={raw_cond:.1f} → Hedged κ={hedged_cond:.1f}\n'
                 f'(Higher κ = more ill-conditioned = worse for Markowitz, irrelevant for HRP)',
                 fontsize=11, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('/home/claude/correlation_heatmap.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # ---- CHART 3: Eigenvalue analysis ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    raw_cov_eig = np.sort(np.linalg.eigvalsh(returns.cov().values))[::-1]
    hedged_cov_eig = np.sort(np.linalg.eigvalsh(hedged.cov().values))[::-1]
    x = range(1, len(raw_cov_eig) + 1)
    
    ax1.semilogy(x, raw_cov_eig, 'o-', color='#DC2626', label='Raw', ms=6)
    ax1.semilogy(x, np.maximum(hedged_cov_eig, 1e-12), 's-', color='#2563EB', label='Hedged', ms=6)
    ax1.set_xlabel('Eigenvalue Index'); ax1.set_ylabel('Eigenvalue (log)')
    ax1.set_title('Covariance Eigenvalue Spectrum', fontsize=12, fontweight='bold')
    ax1.legend(); ax1.grid(True, alpha=0.3)
    
    raw_expl = np.cumsum(raw_cov_eig) / raw_cov_eig.sum()
    h_pos = np.maximum(hedged_cov_eig, 0)
    hedged_expl = np.cumsum(h_pos) / max(h_pos.sum(), 1e-10)
    ax2.plot(x, raw_expl, 'o-', color='#DC2626', label='Raw', ms=6)
    ax2.plot(x, hedged_expl, 's-', color='#2563EB', label='Hedged', ms=6)
    ax2.axhline(y=0.90, color='gray', linestyle='--', alpha=0.5, label='90%')
    ax2.set_xlabel('Components'); ax2.set_ylabel('Cumulative Explained Var')
    ax2.set_title('Effective Dimensionality', fontsize=12, fontweight='bold')
    ax2.legend(); ax2.grid(True, alpha=0.3)
    
    raw_90 = np.argmax(raw_expl >= 0.90) + 1
    hedged_90 = np.argmax(hedged_expl >= 0.90) + 1
    ax2.annotate(f'Raw: {raw_90} PCs', xy=(raw_90, 0.90), xytext=(raw_90+2, 0.75),
                arrowprops=dict(arrowstyle='->', color='#DC2626'), fontsize=9, color='#DC2626')
    if hedged_90 > 0 and hedged_90 != raw_90:
        ax2.annotate(f'Hedged: {hedged_90} PCs', xy=(hedged_90, 0.90), xytext=(hedged_90+2, 0.65),
                    arrowprops=dict(arrowstyle='->', color='#2563EB'), fontsize=9, color='#2563EB')
    
    plt.tight_layout()
    plt.savefig('/home/claude/eigenvalue_analysis.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # ---- CHART 4: Hedge structure breakdown ----
    fig, ax = plt.subplots(figsize=(10, 5))
    data = SyntheticMarketData(seed=42)
    prices = data.generate_prices()
    
    hedge_results = []
    for ticker in list(data.UNIVERSE.keys())[:10]:
        spot = prices[ticker].iloc[-1]
        eq = EquityPosition(ticker=ticker, asset_class=data.UNIVERSE[ticker][0],
                           shares=max(100, int(5000/spot/100)*100),
                           entry_price=spot*0.95, current_price=spot,
                           conviction_score=0.7)
        chain = data.generate_options_chain(ticker, spot, expiry_days=45)
        solver = HedgeKnapsackSolver(eq, chain, budget_pct=0.08)
        diag = solver.diagnostics()
        hedge = solver.solve()
        
        hedge_results.append({
            'ticker': ticker,
            'notional': eq.notional,
            'hedged': hedge is not None,
            'structure': hedge.structure.value if hedge else 'none',
            'delta_reduction': (1 - abs(eq.delta + hedge.net_delta)/eq.delta) if hedge else 0,
            'n_candidates': diag['total_candidates'],
            'cost_bps': (hedge.daily_carry_cost / eq.notional * 252 * 10000) if hedge else 0,
        })
    
    df = pd.DataFrame(hedge_results)
    bar_colors = ['#2563EB' if h else '#E5E7EB' for h in df['hedged']]
    bars = ax.barh(range(len(df)), df['delta_reduction'] * 100, color=bar_colors, alpha=0.8)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([f"{r['ticker']} (${r['notional']:,.0f})" for _, r in df.iterrows()], fontsize=9)
    ax.set_xlabel('Delta Reduction (%)')
    ax.set_title('Hedge Effectiveness by Position\n(Blue = hedged, Gray = no viable hedge)',
                fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    for bar, row in zip(bars, df.itertuples()):
        if row.hedged:
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                   f'{row.structure} ({row.cost_bps:.0f}bps/yr)',
                   va='center', fontsize=8, color='#2563EB')
    
    plt.tight_layout()
    plt.savefig('/home/claude/hedge_breakdown.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print("\n  Charts saved:")
    print("    - performance_charts.png")
    print("    - correlation_heatmap.png")
    print("    - eigenvalue_analysis.png")
    print("    - hedge_breakdown.png")


def main():
    portfolio = run_full_pipeline()
    results, comparison = run_backtest()
    
    print(f"\n\n{'=' * 70}")
    print("  GENERATING CHARTS")
    print("=" * 70)
    generate_all_charts(results, comparison)
    
    comparison.to_csv('/home/claude/strategy_comparison.csv')
    portfolio.summary().to_csv('/home/claude/portfolio_summary.csv', index=False)
    
    print(f"\n{'=' * 70}")
    print("  COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    main()
