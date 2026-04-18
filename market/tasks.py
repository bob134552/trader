"""
Scheduled task: sync daily bars for all active symbols from Alpaca.
Runs once daily after market open (configured in config/scheduler.py).
"""

import logging
from datetime import date, datetime, timedelta, timezone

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
    from collections import defaultdict

    from alpaca.data.historical import NewsClient
    from alpaca.data.requests import NewsRequest
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    from market.models import NewsArticle, NewsSentiment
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

    ticker_set = set(tickers)
    api_key = os.environ.get('ALPACA_API_KEY', '')
    secret_key = os.environ.get('ALPACA_SECRET_KEY', '')
    news_client = NewsClient(api_key, secret_key)
    sia = SentimentIntensityAnalyzer()
    today = date.today()

    # Collect unique articles across all chunks keyed by Alpaca article ID.
    seen_articles: dict[int, object] = {}

    # Alpaca News API accepts up to 50 symbols per request.
    chunk_size = 50
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i:i + chunk_size]
        chunk_set = set(chunk)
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

        scores: dict[str, list[float]] = defaultdict(list)
        for article in articles:
            text = f"{article.headline}. {article.summary or ''}".strip()
            compound = sia.polarity_scores(text)['compound']
            for symbol in (article.symbols or []):
                if symbol in chunk_set:
                    scores[symbol].append(compound)
            # Collect article for dashboard display (dedup by ID).
            a_id = getattr(article, 'id', None)
            if a_id is not None and a_id not in seen_articles:
                seen_articles[a_id] = (article, compound)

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

    # Persist individual articles for the News dashboard page.
    existing_ids = set(
        NewsArticle.objects.filter(article_id__in=seen_articles.keys()).values_list('article_id', flat=True)
    )
    new_articles = []
    for a_id, (article, compound) in seen_articles.items():
        if a_id in existing_ids:
            continue
        # Only store articles that mention at least one of our tracked tickers.
        relevant_tickers = [s for s in (article.symbols or []) if s in ticker_set]
        if not relevant_tickers:
            continue
        pub = getattr(article, 'created_at', None) or datetime.now(timezone.utc)
        new_articles.append(NewsArticle(
            article_id=a_id,
            headline=article.headline or '',
            summary=(article.summary or '')[:500],
            url=getattr(article, 'url', '') or '',
            tickers=relevant_tickers,
            sentiment_score=round(compound, 4),
            published_at=pub,
        ))
    if new_articles:
        NewsArticle.objects.bulk_create(new_articles, ignore_conflicts=True)
        logger.info('Saved %d new news articles', len(new_articles))

    # Prune articles older than 7 days.
    cutoff = datetime.now(timezone.utc) - timedelta(days=7)
    deleted, _ = NewsArticle.objects.filter(published_at__lt=cutoff).delete()
    if deleted:
        logger.info('Pruned %d old news articles', deleted)

    logger.info('News sentiment synced for %d symbols', len(tickers))
