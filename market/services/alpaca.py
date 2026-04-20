"""
Alpaca market data service.

Fetches historical daily bars and current prices via alpaca-py.
Stores results into the market.Bar / market.Symbol tables.

Requires these env vars (loaded via python-dotenv in settings.py):
    ALPACA_API_KEY
    ALPACA_SECRET_KEY
    ALPACA_PAPER  (True / False)
"""

import logging
import os
from datetime import date, datetime, timedelta, timezone

import pandas as pd
from alpaca.data import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestBarRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame

from market.models import Bar, Symbol

logger = logging.getLogger(__name__)

_client: StockHistoricalDataClient | None = None
_calendar_client = None  # TradingClient; created lazily for calendar lookups


def _get_client() -> StockHistoricalDataClient:
    global _client
    if _client is None:
        api_key = os.environ['ALPACA_API_KEY']
        secret_key = os.environ['ALPACA_SECRET_KEY']
        _client = StockHistoricalDataClient(api_key, secret_key)
    return _client


def get_last_trading_day() -> date:
    """
    Return the most recent completed trading day using Alpaca's market
    calendar API. Falls back to yesterday if the API call fails so that
    the caller always gets a usable date.
    """
    global _calendar_client
    try:
        from alpaca.trading import TradingClient
        from alpaca.trading.requests import GetCalendarRequest
        if _calendar_client is None:
            _calendar_client = TradingClient(
                os.environ['ALPACA_API_KEY'],
                os.environ['ALPACA_SECRET_KEY'],
                paper=os.environ.get('ALPACA_PAPER', 'True').lower() == 'true',
            )
        today = date.today()
        # Fetch up to the day before today so we only get completed sessions.
        start = today - timedelta(days=7)
        end = today - timedelta(days=1)
        calendar = _calendar_client.get_calendar(
            GetCalendarRequest(start=str(start), end=str(end))
        )
        if calendar:
            return calendar[-1].date
    except Exception:
        logger.exception(
            'Failed to fetch Alpaca calendar; falling back to yesterday'
        )
    return date.today() - timedelta(days=1)


def sync_daily_bars(ticker: str, start: date, end: date | None = None) -> int:
    """
    Download daily bars for *ticker* from Alpaca and upsert into the DB.

    Returns the number of bars inserted/updated.
    """
    end = end or date.today()
    client = _get_client()

    request = StockBarsRequest(
        symbol_or_symbols=ticker,
        timeframe=TimeFrame.Day,
        start=datetime(start.year, start.month, start.day, tzinfo=timezone.utc),
        end=datetime(end.year, end.month, end.day, 23, 59, tzinfo=timezone.utc),
    )

    bar_set = client.get_stock_bars(request)
    bars = bar_set.df

    if bars.empty:
        logger.warning('No bars returned for %s %s -> %s', ticker, start, end)
        return 0

    # alpaca-py returns a MultiIndex (symbol, timestamp); drop the symbol level.
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.xs(ticker, level='symbol')

    symbol_obj, _ = Symbol.objects.get_or_create(ticker=ticker)
    count = 0

    for ts, row in bars.iterrows():
        _, created = Bar.objects.update_or_create(
            symbol=symbol_obj,
            timestamp=ts.to_pydatetime(),
            timeframe=Bar.TIMEFRAME_1D,
            defaults={
                'open': float(row['open']),
                'high': float(row['high']),
                'low': float(row['low']),
                'close': float(row['close']),
                'volume': int(row['volume']),
            },
        )
        if created:
            count += 1

    logger.info('Synced %d new bars for %s', count, ticker)
    return count


def fetch_hourly_bars(ticker: str, start: date, end: date | None = None):
    """
    Fetch hourly bars from Alpaca for *ticker* and return a DataFrame.
    Does not touch the database. Safe to call from multiple threads.
    Returns an empty DataFrame if no data is available.
    """
    end = end or date.today()
    client = _get_client()

    request = StockBarsRequest(
        symbol_or_symbols=ticker,
        timeframe=TimeFrame.Hour,
        start=datetime(start.year, start.month, start.day, tzinfo=timezone.utc),
        end=datetime(end.year, end.month, end.day, 23, 59, tzinfo=timezone.utc),
        feed='iex',
    )

    bar_set = client.get_stock_bars(request)
    bars = bar_set.df

    if bars.empty:
        return bars

    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.xs(ticker, level='symbol')

    return bars


def sync_hourly_bars(ticker: str, start: date, end: date | None = None) -> int:
    """
    Download hourly bars for *ticker* from Alpaca and upsert into the DB.

    Typically called during market hours to keep intraday context fresh.
    Returns the number of bars inserted/updated.
    """
    bars = fetch_hourly_bars(ticker, start=start, end=end)

    if bars.empty:
        return 0

    symbol_obj, _ = Symbol.objects.get_or_create(ticker=ticker)
    count = 0

    for ts, row in bars.iterrows():
        _, created = Bar.objects.update_or_create(
            symbol=symbol_obj,
            timestamp=ts.to_pydatetime(),
            timeframe=Bar.TIMEFRAME_1H,
            defaults={
                'open': float(row['open']),
                'high': float(row['high']),
                'low': float(row['low']),
                'close': float(row['close']),
                'volume': int(row['volume']),
            },
        )
        if created:
            count += 1

    if count:
        logger.info('Synced %d new hourly bars for %s', count, ticker)
    return count


def get_latest_price(ticker: str) -> float | None:
    """
    Return the latest trade price for *ticker*, or None on failure.
    """
    try:
        client = _get_client()
        request = StockLatestBarRequest(symbol_or_symbols=ticker)
        bar_set = client.get_stock_latest_bar(request)
        return float(bar_set[ticker].close)
    except Exception:
        logger.exception('Failed to fetch latest price for %s', ticker)
        return None


def bars_as_dataframe(ticker: str, timeframe: str = Bar.TIMEFRAME_1D) -> pd.DataFrame:
    """
    Load all stored bars for *ticker* from the DB and return as a DataFrame
    with columns: open, high, low, close, volume and a DatetimeIndex.
    """
    qs = (
        Bar.objects
        .filter(symbol__ticker=ticker, timeframe=timeframe)
        .order_by('timestamp')
        .values('timestamp', 'open', 'high', 'low', 'close', 'volume')
    )

    records = list(qs)
    if not records:
        return pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])

    df = pd.DataFrame.from_records(records, index='timestamp')
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def get_stock_snapshot(ticker: str) -> dict | None:
    """
    Return a metrics dict for *ticker* using Alpaca's snapshot endpoint.

    Keys returned:
        price, prev_close, change, change_pct, open, high, low, volume
    Returns None on failure.
    """
    try:
        client = _get_client()
        request = StockSnapshotRequest(symbol_or_symbols=ticker)
        snapshots = client.get_stock_snapshot(request)
        snap = snapshots.get(ticker)
        if snap is None:
            return None

        daily = snap.daily_bar
        prev = snap.previous_daily_bar
        price = float(snap.latest_trade.price) if snap.latest_trade else float(daily.close)
        prev_close = float(prev.close) if prev else None
        change = price - prev_close if prev_close else None
        change_pct = (change / prev_close * 100) if prev_close else None

        return {
            'price': price,
            'prev_close': prev_close,
            'change': change,
            'change_pct': change_pct,
            'open': float(daily.open),
            'high': float(daily.high),
            'low': float(daily.low),
            'volume': int(daily.volume),
        }
    except Exception:
        logger.exception('Failed to fetch snapshot for %s', ticker)
        return None
