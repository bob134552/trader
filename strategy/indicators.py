"""
Technical indicator definitions using pandas-ta.

All functions expect a DataFrame with lowercase columns:
    open, high, low, close, volume
Timestamps as the index (DatetimeIndex).
"""

import pandas as pd
import pandas_ta as ta  # noqa: F401 — registers the .ta accessor on DataFrame

# Columns produced by add_indicators() that the model trains on.
FEATURE_COLS = [
    'MACD_12_26_9',
    'MACDh_12_26_9',
    'MACDs_12_26_9',
    'BBL_20_2.0',
    'BBU_20_2.0',
    'BBB_20_2.0',
    'BBP_20_2.0',
    'volume_ratio',
    'return_1d',
    'return_5d',
    'return_20d',
    'atr_14_pct',
    'overnight_gap',
    'hl_ratio',
    'day_of_week',
    'return_1d_vol_adj',
    'rsi_extreme',
    'spy_relative',
]

# Minimum bars needed before any indicator is valid (50-bar return is the
# slowest computation; 60 provides headroom for clean rolling windows).
MIN_BARS = 60


def add_indicators(
    df: pd.DataFrame,
    spy_returns: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Append indicator columns to an OHLCV DataFrame.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.
        spy_returns: Optional Series (same DatetimeIndex) of SPY 1-day
            pct-change returns. Used to compute spy_relative. When None,
            spy_relative is set to 0 (no SPY benchmark available).

    Returns a new DataFrame (does not modify in place).
    """
    df = df.copy()

    # Use the functional API (ta.xxx(series)) — always returns Series or
    # predictably shaped DataFrames, unlike the .ta accessor which varies.
    close = df['close']

    # RSI computed internally for rsi_extreme; not exposed in FEATURE_COLS.
    rsi_14 = ta.rsi(close, length=14)

    macd = ta.macd(close, fast=12, slow=26, signal=9)
    if macd is not None and not macd.empty:
        macd.columns = ['MACD_12_26_9', 'MACDh_12_26_9', 'MACDs_12_26_9']
        df = pd.concat([df, macd], axis=1)
    else:
        df['MACD_12_26_9'] = float('nan')
        df['MACDh_12_26_9'] = float('nan')
        df['MACDs_12_26_9'] = float('nan')

    bb = ta.bbands(close, length=20, std=2)
    if bb is not None and not bb.empty:
        bb.columns = [
            'BBL_20_2.0', 'BBM_20_2.0',
            'BBU_20_2.0', 'BBB_20_2.0', 'BBP_20_2.0',
        ]
        # BBM is SMA_20 by definition — exclude to avoid a redundant feature.
        keep = ['BBL_20_2.0', 'BBU_20_2.0', 'BBB_20_2.0', 'BBP_20_2.0']
        df = pd.concat([df, bb[keep]], axis=1)
    else:
        for col in ['BBL_20_2.0', 'BBU_20_2.0', 'BBB_20_2.0', 'BBP_20_2.0']:
            df[col] = float('nan')

    df['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
    df['return_1d'] = close.pct_change(1)
    df['return_5d'] = close.pct_change(5)
    df['return_20d'] = close.pct_change(20)

    atr = ta.atr(df['high'], df['low'], close, length=14)
    df['atr_14_pct'] = atr / close
    df['overnight_gap'] = df['open'] / close.shift(1) - 1
    df['hl_ratio'] = (df['high'] - df['low']) / close
    df['day_of_week'] = df.index.dayofweek.astype(float)
    rolling_std = df['return_1d'].rolling(20).std().replace(0, float('nan'))
    df['return_1d_vol_adj'] = df['return_1d'] / rolling_std

    # Non-directional RSI distance from neutral (0 = at 50, 1 = at extreme).
    df['rsi_extreme'] = (rsi_14 - 50).abs() / 50

    # Excess 1-day return vs SPY benchmark (0 if SPY bars not available).
    if spy_returns is not None:
        aligned = spy_returns.reindex(df.index).fillna(0.0)
        df['spy_relative'] = df['return_1d'] - aligned
    else:
        df['spy_relative'] = 0.0

    return df


def latest_feature_snapshot(df: pd.DataFrame) -> dict:
    """
    Return the most recent row of indicator values as a plain dict.
    Returns an empty dict if the latest row has any NaN features.
    """
    df = add_indicators(df)
    row = df[FEATURE_COLS].iloc[-1]
    if row.isna().any():
        return {}
    return row.to_dict()
