"""
Scheduled task: sync daily bars for all active symbols from Alpaca.
Runs once daily after market open (configured in config/scheduler.py).
"""
import os
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone

from django.db.utils import OperationalError

from market.models import Symbol

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# VIX regime sync
# ---------------------------------------------------------------------------


def sync_vix_daily():
    """
    Fetch the latest VIX close from Yahoo Finance, classify the regime, and
    upsert a MarketRegime record for today.

    Regime thresholds:
      low:     VIX < 15
      normal:  15 <= VIX < 25
      high:    25 <= VIX < 35
      extreme: VIX >= 35
    """
    try:
        import yfinance as yf
        from market.models import MarketRegime

        ticker = yf.Ticker('^VIX')
        hist = ticker.history(period='2d')
        if hist.empty:
            logger.warning('sync_vix_daily: no data returned from yfinance for ^VIX')
            return

        vix_close = float(hist['Close'].iloc[-1])
        today = date.today()

        if vix_close < 15:
            regime = MarketRegime.LOW
        elif vix_close < 25:
            regime = MarketRegime.NORMAL
        elif vix_close < 35:
            regime = MarketRegime.HIGH
        else:
            regime = MarketRegime.EXTREME

        obj, created = MarketRegime.objects.update_or_create(
            date=today,
            defaults={'vix_close': vix_close, 'regime': regime},
        )
        action = 'Created' if created else 'Updated'
        logger.info('%s MarketRegime: %s VIX=%.2f regime=%s', action, today, vix_close, regime)
    except ImportError:
        logger.warning('sync_vix_daily: yfinance not installed; skipping')
    except Exception:
        logger.exception('sync_vix_daily failed')


# ---------------------------------------------------------------------------
# Congressional trade sync
# ---------------------------------------------------------------------------

def sync_congress_trades():
    """
    Pull recent congressional trades from QuiverQuant for every active symbol
    and upsert CongressTrade records. Records older than 90 days are pruned.

    Requires QUIVER_API_KEY in settings/env.
    """
    try:
        import requests
        from django.conf import settings

        from market.models import CongressTrade

        api_key = os.environ.get('QUIVER_API_KEY') or getattr(settings, 'QUIVER_API_KEY', None)
        if not api_key:
            logger.warning('sync_congress_trades: QUIVER_API_KEY not set; skipping')
            return

        headers = {
            'Accept': 'application/json',
            'Authorization': f'Token {api_key}',
        }
        base_url = 'https://api.quiverquant.com/beta/live/congresstrading'
        tickers = list(Symbol.objects.filter(active=True).values_list('ticker', flat=True))

        created_count = 0
        skipped_count = 0

        for ticker in tickers:
            try:
                url = f'{base_url}/{ticker}'
                resp = requests.get(url, headers=headers, timeout=15)
                if resp.status_code == 404:
                    continue
                if not resp.ok:
                    logger.warning('sync_congress_trades: %s returned HTTP %d', ticker, resp.status_code)
                    continue

                records = resp.json()
                if not isinstance(records, list):
                    continue

                for rec in records:
                    try:
                        raw_type = (rec.get('Transaction') or '').lower()
                        if raw_type in ('purchase', 'buy'):
                            trade_type = CongressTrade.PURCHASE
                        elif 'sale' in raw_type or raw_type == 'sell':
                            trade_type = CongressTrade.SALE
                        else:
                            trade_type = CongressTrade.EXCHANGE

                        politician = rec.get('Representative') or rec.get('Senator') or ''
                        tx_date_raw = rec.get('TransactionDate') or rec.get('Date') or ''
                        disc_date_raw = rec.get('DisclosureDate') or tx_date_raw

                        from datetime import datetime as _dt

                        def _parse(s):
                            for fmt in ('%Y-%m-%d', '%m/%d/%Y', '%Y-%m-%dT%H:%M:%S'):
                                try:
                                    return _dt.strptime(s[:10], fmt).date()
                                except ValueError:
                                    continue
                            return date.today()

                        tx_date = _parse(tx_date_raw)
                        disc_date = _parse(disc_date_raw)

                        # Stable external ID from key fields.
                        ext_id = f'{politician}|{ticker}|{trade_type}|{tx_date}'

                        # Parse amount range e.g. "$1,001 - $15,000".
                        amount_str = rec.get('Amount') or ''
                        parts = amount_str.replace('$', '').replace(',', '').split('-')

                        def _money(s):
                            try:
                                return int(float(s.strip()))
                            except (ValueError, AttributeError):
                                return 0

                        amount_low = _money(parts[0]) if parts else 0
                        amount_high = _money(parts[1]) if len(parts) > 1 else amount_low

                        _, was_created = CongressTrade.objects.get_or_create(
                            external_id=ext_id,
                            defaults={
                                'politician': politician,
                                'ticker': ticker,
                                'trade_type': trade_type,
                                'amount_low': amount_low,
                                'amount_high': amount_high,
                                'transaction_date': tx_date,
                                'disclosure_date': disc_date,
                            },
                        )
                        if was_created:
                            created_count += 1
                        else:
                            skipped_count += 1
                    except Exception:
                        logger.debug(
                            'sync_congress_trades: error parsing record for %s', ticker, exc_info=True
                        )

            except Exception:
                logger.debug('sync_congress_trades: request failed for %s', ticker, exc_info=True)

        logger.info('sync_congress_trades: created=%d skipped=%d', created_count, skipped_count)

        # Prune stale records older than 90 days.
        cutoff = date.today() - timedelta(days=90)
        deleted, _ = CongressTrade.objects.filter(transaction_date__lt=cutoff).delete()
        if deleted:
            logger.info('sync_congress_trades: pruned %d records older than 90 days', deleted)

    except Exception:
        logger.exception('sync_congress_trades failed')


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
