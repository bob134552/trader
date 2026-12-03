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
    # Intraday (hourly) features — filled with 0.0 when hourly bars are absent.
    'hourly_return_3',
    'hourly_rsi',
    'hourly_volume_ratio',
]

# Minimum bars needed before any indicator is valid (50-bar return is the
# slowest computation; 60 provides headroom for clean rolling windows).
MIN_BARS = 60


def add_hourly_features(
    hourly_df: pd.DataFrame,
) -> dict:
    """
    Compute intraday features from an hourly OHLCV DataFrame.

    Args:
        hourly_df: Hourly OHLCV DataFrame with DatetimeIndex, sorted ascending.

    Returns a dict with keys:
        hourly_return_3: 3-bar (3-hour) return on the latest close
        hourly_rsi: 14-period RSI value on the latest bar
        hourly_volume_ratio: latest bar's volume vs 20-bar hourly average
    All values default to 0.0 if the DataFrame is too short.
    """
    defaults = {'hourly_return_3': 0.0, 'hourly_rsi': 0.0, 'hourly_volume_ratio': 0.0}
    if hourly_df is None or len(hourly_df) < 5:
        return defaults

    close = hourly_df['close']
    volume = hourly_df['volume']

    try:
        # 3-bar (3-hour) momentum return.
        if len(close) >= 4:
            defaults['hourly_return_3'] = float(close.iloc[-1] / close.iloc[-4] - 1)

        # RSI-14 on hourly bars; NaN-safe.
        rsi_series = ta.rsi(close, length=14)
        if rsi_series is not None and not rsi_series.empty:
            val = rsi_series.iloc[-1]
            if not pd.isna(val):
                defaults['hourly_rsi'] = float(val)

        # Volume vs 20-bar hourly average.
        if len(volume) >= 20:
            avg_vol = volume.rolling(20).mean().iloc[-1]
            if avg_vol and avg_vol > 0:
                defaults['hourly_volume_ratio'] = float(volume.iloc[-1] / avg_vol)
    except Exception:
        pass

    return defaults


def add_indicators(
    df: pd.DataFrame,
    spy_returns: pd.Series | None = None,
    hourly_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Append indicator columns to an OHLCV DataFrame.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.
        spy_returns: Optional Series (same DatetimeIndex) of SPY 1-day
            pct-change returns. Used to compute spy_relative. When None,
            spy_relative is set to 0 (no SPY benchmark available).
        hourly_df: Optional hourly OHLCV DataFrame for intraday features.
            When None, hourly features are set to 0.0.

    Returns a new DataFrame (does not modify in place).
    """
    df = df.copy()
    # One cast for every caller: ta-lib/pandas-ta need float, not int or object.
    ohlcv = ['open', 'high', 'low', 'close', 'volume']
    df[ohlcv] = df[ohlcv].astype(float)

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
    df['return_1d'] = close.pct_change(1, fill_method=None)
    df['return_5d'] = close.pct_change(5, fill_method=None)
    df['return_20d'] = close.pct_change(20, fill_method=None)

    atr = ta.atr(df['high'], df['low'], close, length=14)
    # pandas-ta returns None when the window is too short or all NaN.
    df['atr_14_pct'] = (atr if atr is not None else float('nan')) / close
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

    # Intraday features from hourly bars. Default to 0.0 when unavailable so
    # the model can still run on symbols with no hourly history in the DB yet.
    hourly_vals = add_hourly_features(hourly_df)
    df['hourly_return_3'] = hourly_vals['hourly_return_3']
    df['hourly_rsi'] = hourly_vals['hourly_rsi']
    df['hourly_volume_ratio'] = hourly_vals['hourly_volume_ratio']

    return df


def latest_feature_snapshot(
    df: pd.DataFrame,
    hourly_df: pd.DataFrame | None = None,
) -> dict:
    """
    Return the most recent row of indicator values as a plain dict.
    Returns an empty dict if the latest row has any NaN features.
    """
    df = add_indicators(df, hourly_df=hourly_df)
    row = df[FEATURE_COLS].iloc[-1]
    if row.isna().any():
        return {}
    return row.to_dict()
