"""
Scheduled task: sync daily bars for all active symbols from Alpaca.
Runs once daily after market open (configured in config/scheduler.py).
"""

import logging
from datetime import date, timedelta

from django.db.utils import OperationalError

from market.models import Symbol

logger = logging.getLogger(__name__)


def sync_bars():
    """
    Sync yesterday's daily bar for every active symbol.
    If the StrategyConfig watchlist is non-empty, only sync those symbols.
    """
    from market.services.alpaca import sync_daily_bars
    from strategy.risk import get_active_config

    try:
        config = get_active_config()
        if config.watchlist:
            tickers = list(Symbol.objects.filter(ticker__in=config.watchlist, active=True).values_list('ticker', flat=True))
        else:
            tickers = list(Symbol.objects.filter(active=True).values_list('ticker', flat=True))
    except OperationalError:
        logger.warning('DB not ready yet; skipping sync_bars')
        return

    if not tickers:
        logger.info('No active symbols to sync')
        return

    yesterday = date.today() - timedelta(days=1)

    for ticker in tickers:
        try:
            sync_daily_bars(ticker, start=yesterday, end=yesterday)
        except Exception:
            logger.exception('Failed to sync bars for %s', ticker)
