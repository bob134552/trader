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


def sync_news_sentiment():
    """
    Pull the last 24 hours of Alpaca news for every active (or watchlisted)
    symbol, score each headline with VADER, and upsert a daily average into
    the NewsSentiment table.

    Runs at 09:30 ET Mon-Fri, before signal generation.
    """
    import os
    from datetime import datetime, timezone

    from alpaca.data.historical import NewsClient
    from alpaca.data.requests import NewsRequest
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    from market.models import NewsSentiment
    from strategy.risk import get_active_config

    try:
        config = get_active_config()
        if config.watchlist:
            tickers = list(Symbol.objects.filter(ticker__in=config.watchlist, active=True).values_list('ticker', flat=True))
        else:
            tickers = list(Symbol.objects.filter(active=True).values_list('ticker', flat=True))
    except OperationalError:
        logger.warning('DB not ready; skipping sync_news_sentiment')
        return

    if not tickers:
        return

    api_key = os.environ.get('ALPACA_API_KEY', '')
    secret_key = os.environ.get('ALPACA_SECRET_KEY', '')
    news_client = NewsClient(api_key, secret_key)
    sia = SentimentIntensityAnalyzer()
    today = date.today()

    # Alpaca News API accepts up to 50 symbols per request.
    chunk_size = 50
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i:i + chunk_size]
        try:
            response = news_client.get_news(NewsRequest(
                symbols=','.join(chunk),
                limit=200,
                sort='desc',
            ))
            articles = [a for news_list in response.data.values() for a in news_list]
        except Exception:
            logger.exception('Alpaca news fetch failed for chunk starting at %d', i)
            continue

        # Group scores by ticker → date.
        from collections import defaultdict
        scores: dict[str, list[float]] = defaultdict(list)
        for article in articles:
            text = f"{article.headline}. {article.summary or ''}".strip()
            compound = sia.polarity_scores(text)['compound']
            for symbol in (article.symbols or []):
                if symbol in chunk:
                    scores[symbol].append(compound)

        for ticker, ticker_scores in scores.items():
            if not ticker_scores:
                continue
            avg = sum(ticker_scores) / len(ticker_scores)
            NewsSentiment.objects.update_or_create(
                ticker=ticker,
                date=today,
                defaults={'score': round(avg, 4), 'article_count': len(ticker_scores)},
            )
            logger.debug('%s sentiment=%+.3f from %d articles', ticker, avg, len(ticker_scores))

    logger.info('News sentiment synced for %d symbols', len(tickers))
