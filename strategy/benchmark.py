"""
Benchmark maths for backtests.

Pure functions (no Django, no network) so the strategy and its benchmarks are
scored by exactly the same code and can be unit-tested.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def perf_stats(equity: pd.Series) -> dict:
    """
    Score a daily equity curve.

    Returns total_return_pct, cagr_pct, sharpe (annualised, rf = 0),
    max_drawdown_pct (negative number) and days.
    """
    equity = equity.dropna().astype(float)
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return {'total_return_pct': 0.0, 'cagr_pct': 0.0, 'sharpe': 0.0,
                'max_drawdown_pct': 0.0, 'days': len(equity)}

    returns = equity.pct_change().dropna()
    total = equity.iloc[-1] / equity.iloc[0] - 1
    years = len(returns) / TRADING_DAYS
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else -1.0
    std = returns.std()
    sharpe = returns.mean() / std * np.sqrt(TRADING_DAYS) if std > 0 else 0.0
    drawdown = equity / equity.cummax() - 1

    return {
        'total_return_pct': float(total * 100),
        'cagr_pct': float(cagr * 100),
        'sharpe': float(sharpe),
        'max_drawdown_pct': float(drawdown.min() * 100),
        'days': len(equity),
    }


def buy_and_hold_equity(prices: pd.DataFrame, cash: float) -> pd.Series:
    """
    Equal-weight buy-and-hold: split cash evenly across the columns of
    `prices` (one column per symbol, indexed by date) on the first date and
    never rebalance. Fractional shares, no fees: a deliberately strong benchmark.
    """
    prices = prices.sort_index().ffill().dropna(axis=1, how='all').dropna()
    if prices.empty:
        return pd.Series(dtype=float)
    shares = (cash / prices.shape[1]) / prices.iloc[0]
    return (prices * shares).sum(axis=1)


def equity_curve_points(equity: pd.Series, max_points: int = 1000) -> list[list]:
    """
    Daily equity as [[YYYY-MM-DD, value], ...] for storing with a BacktestRun.

    Keeps the last value per day and thins evenly to at most `max_points`
    (always keeping the final day), so the JSON stays small.
    """
    if equity is None or len(equity) == 0:
        return []
    daily = equity.groupby(pd.to_datetime(equity.index).date).last()
    step = max(1, -(-len(daily) // max_points))
    picked = daily.iloc[::step]
    if picked.index[-1] != daily.index[-1]:
        picked = pd.concat([picked, daily.iloc[[-1]]])
    return [[d.isoformat(), round(float(v), 2)] for d, v in picked.items()]
