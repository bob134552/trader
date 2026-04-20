"""
Scheduled task: sync daily bars for all active symbols from Alpaca.
Runs once daily after market open (configured in config/scheduler.py).
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone

from django.db.utils import OperationalError

from market.models import Symbol

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sentiment scoring helpers
# ---------------------------------------------------------------------------
_finbert_pipeline = None


def _get_finbert():
    """
    Lazy-load the FinBERT text-classification pipeline.
    Returns None and falls back to VADER if transformers is not installed
    or if the model download fails.
    """
    global _finbert_pipeline
    if _finbert_pipeline is not None:
        return _finbert_pipeline
    try:
        from transformers import pipeline
        logger.info('Loading FinBERT pipeline (ProsusAI/finbert)...')
        _finbert_pipeline = pipeline(
            'text-classification',
            model='ProsusAI/finbert',
            top_k=None,
            device=-1,  # CPU
        )
        logger.info('FinBERT pipeline loaded successfully')
    except (ImportError, Exception) as exc:
        logger.info(
            'FinBERT unavailable (%s); VADER will be used for sentiment',
            exc,
        )
    return _finbert_pipeline


def _score_text(text: str, finbert, sia) -> float:
    """
    Score *text* using FinBERT if available, VADER otherwise.
    Returns a compound score in [-1.0, +1.0].
    """
    if finbert is not None:
        try:
            results = finbert(text[:512])
            # pipeline(..., top_k=None) returns [[{label, score}, ...]]
            if results and isinstance(results[0], list):
                results = results[0]
            scores = {r['label'].lower(): r['score'] for r in results}
            return scores.get('positive', 0.0) - scores.get('negative', 0.0)
        except Exception:
            pass  # fall through to VADER on any inference error
    return sia.polarity_scores(text)['compound']


def sync_bars():
    """
    Sync the last trading day's daily bar for every active symbol.
    Uses the Alpaca market calendar to find the correct date so that
    running on Monday fetches Friday's bar rather than Sunday's.
    If the StrategyConfig watchlist is non-empty, only sync those symbols.
    """
    from market.services.alpaca import get_last_trading_day, sync_daily_bars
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

    last_trading_day = get_last_trading_day()
    logger.info('Syncing bars for %s', last_trading_day)

    for ticker in tickers:
        try:
            sync_daily_bars(ticker, start=last_trading_day, end=last_trading_day)
        except Exception:
            logger.exception('Failed to sync bars for %s', ticker)


def sync_hourly_bars():
    """
    Sync today's hourly bars for every active / watchlisted symbol.
    Runs every 30 minutes during market hours so the DB always holds
    fresh intraday context for signal generation and dashboards.
    """
    from market.services.alpaca import sync_hourly_bars as _sync_hourly
    from strategy.risk import get_active_config

    try:
        config = get_active_config()
        if config.watchlist:
            tickers = list(
                Symbol.objects
                .filter(ticker__in=config.watchlist, active=True)
                .values_list('ticker', flat=True)
            )
        else:
            tickers = list(
                Symbol.objects.filter(active=True)
                .values_list('ticker', flat=True)
            )
    except OperationalError:
        logger.warning('DB not ready; skipping sync_hourly_bars')
        return

    if not tickers:
        return

    today = date.today()

    def _fetch(ticker):
        try:
            _sync_hourly(ticker, start=today, end=today)
        except Exception:
            logger.exception('Failed to sync hourly bars for %s', ticker)

    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(_fetch, t): t for t in tickers}
        for future in as_completed(futures):
            future.result()  # re-raises any unhandled exception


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
    finbert = _get_finbert()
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
            compound = _score_text(text, finbert, sia)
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
