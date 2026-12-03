"""
SMA crossover strategy: long when the fast SMA crosses above the slow SMA,
flat when it crosses back below. Long-only, daily bars.

Pure functions (no Django ORM, no network) so they can be unit-tested and
reused by the backtest command and, later, live signal generation.
"""

import pandas as pd
import pandas_ta as ta

DEFAULT_FAST = 20
DEFAULT_SLOW = 50

GOLDEN_CROSS = 1   # fast crosses above slow: enter long
DEATH_CROSS = -1   # fast crosses below slow: exit


def sma_crossover(close: pd.Series, fast: int = DEFAULT_FAST, slow: int = DEFAULT_SLOW) -> pd.DataFrame:
    """
    Compute fast/slow SMAs with pandas-ta and mark crossovers.

    Returns a DataFrame indexed like `close` with columns:
        sma_fast, sma_slow: the moving averages (NaN during warm-up)
        cross: +1 on the bar the fast SMA closes above the slow SMA after
               being at or below it, -1 on the reverse, else 0.
    A cross is only reported once both SMAs exist on this bar and the last.
    """
    if fast < 1 or slow < 1:
        raise ValueError('SMA lengths must be positive')
    if fast >= slow:
        raise ValueError(f'fast ({fast}) must be shorter than slow ({slow})')

    close = close.astype(float)
    sma_fast = ta.sma(close, length=fast)
    sma_slow = ta.sma(close, length=slow)
    # pandas-ta returns None when the series is shorter than the window.
    if sma_fast is None:
        sma_fast = pd.Series(float('nan'), index=close.index)
    if sma_slow is None:
        sma_slow = pd.Series(float('nan'), index=close.index)

    above = sma_fast > sma_slow
    valid = sma_fast.notna() & sma_slow.notna()
    prev_above = above.shift(1, fill_value=False)
    prev_valid = valid.shift(1, fill_value=False)
    both_valid = valid & prev_valid

    cross = pd.Series(0, index=close.index, dtype=int)
    cross[both_valid & above & ~prev_above] = GOLDEN_CROSS
    cross[both_valid & ~above & prev_above] = DEATH_CROSS

    return pd.DataFrame({'sma_fast': sma_fast, 'sma_slow': sma_slow, 'cross': cross})


def add_crossover_columns(bars: pd.DataFrame, fast: int = DEFAULT_FAST, slow: int = DEFAULT_SLOW) -> pd.DataFrame:
    """
    Add sma_fast, sma_slow and cross columns to a long-form PyBroker frame
    (columns: date, symbol, open, high, low, close, volume), per symbol.
    """
    bars = bars.sort_values(['symbol', 'date']).reset_index(drop=True)
    parts = [
        sma_crossover(group['close'], fast, slow)
        for _, group in bars.groupby('symbol', sort=False)
    ]
    signals = pd.concat(parts) if parts else pd.DataFrame(columns=['sma_fast', 'sma_slow', 'cross'])
    return bars.join(signals)
