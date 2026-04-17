"""
Technical indicator definitions using pandas-ta.

All functions expect a DataFrame with lowercase columns:
    open, high, low, close, volume
Timestamps as the index (DatetimeIndex).
"""

import pandas as pd
import pandas_ta as ta

# Columns produced by add_indicators() that the model trains on.
FEATURE_COLS = [
    'RSI_14',
    'SMA_20',
    'SMA_50',
    'MACD_12_26_9',
    'MACDh_12_26_9',
    'MACDs_12_26_9',
    'BBL_20_2.0',
    'BBM_20_2.0',
    'BBU_20_2.0',
    'BBB_20_2.0',
    'BBP_20_2.0',
    'volume_ratio',
    'return_1d',
    'return_5d',
]

# Minimum bars needed before any indicator is valid (SMA_50 is the slowest).
MIN_BARS = 60


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append indicator columns to an OHLCV DataFrame.
    Returns a new DataFrame (does not modify in place).
    """
    df = df.copy()

    df.ta.rsi(length=14, append=True)
    df.ta.sma(length=20, append=True)
    df.ta.sma(length=50, append=True)
    df.ta.macd(fast=12, slow=26, signal=9, append=True)
    df.ta.bbands(length=20, std=2, append=True)

    df['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
    df['return_1d'] = df['close'].pct_change(1)
    df['return_5d'] = df['close'].pct_change(5)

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
