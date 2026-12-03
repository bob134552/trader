"""
Scheduled tasks for signal generation and order routing.
Runs after sync_bars has populated the latest bar (configured in config/scheduler.py).
"""

import logging

from django.db.utils import OperationalError

logger = logging.getLogger(__name__)

# Minimum number of bars a symbol must have before the model will run on it.
MIN_BARS_REQUIRED = 60


def _prescreen(tickers: list[str]) -> tuple[list[str], dict]:
    """
    Quick momentum pre-screen: keep only symbols whose 20-day return is positive
    and whose recent volume is above its 20-day average.

    Returns (passed_tickers, bar_cache) where bar_cache maps ticker -> DataFrame.
    Returning the cache here avoids a second DB round-trip in the main signal loop.
    """
    from market.services.alpaca import bars_as_dataframe

    passed = []
    bar_cache: dict = {}
    for ticker in tickers:
        try:
            df = bars_as_dataframe(ticker)
            bar_cache[ticker] = df
            if len(df) < MIN_BARS_REQUIRED:
                passed.append(ticker)  # not enough history yet — keep for now
                continue

            close = df['close']
            volume = df['volume']

            momentum_ok = close.iloc[-1] > close.iloc[-20]
            volume_ok = volume.iloc[-1] > volume.rolling(20).mean().iloc[-1]

            if momentum_ok or volume_ok:
                passed.append(ticker)
            else:
                logger.debug('Pre-screen filtered out %s (low momentum + volume)', ticker)
        except Exception:
            passed.append(ticker)  # keep on error so we don't silently drop symbols

    logger.info('Pre-screen: %d / %d symbols passed', len(passed), len(tickers))
    return passed, bar_cache


def _get_today_sentiment(ticker: str) -> float | None:
    """
    Return today's mean VADER sentiment score for *ticker* from the DB,
    or None if no record exists (sync_news_sentiment hasn't run yet today).
    """
    import datetime
    from market.models import NewsSentiment
    try:
        record = NewsSentiment.objects.get(ticker=ticker, date=datetime.date.today())
        return record.score
    except NewsSentiment.DoesNotExist:
        return None


def _get_congress_signal(ticker: str, config) -> str | None:
    """
    Return 'buy', 'sell', or None based on the most recent CongressTrade
    within config.congress_lookback_days for the configured politicians.

    Trade type logic:
      PURCHASE → 'buy'
      SALE     → 'sell'
      EXCHANGE → ignored (structural, not directional)
    """
    import datetime
    from market.models import CongressTrade

    cutoff = datetime.date.today() - datetime.timedelta(days=config.congress_lookback_days)
    politicians = [p.strip() for p in (config.congress_politicians or [])]
    if not politicians:
        return None

    trade = (
        CongressTrade.objects
        .filter(
            ticker=ticker,
            politician__in=politicians,
            transaction_date__gte=cutoff,
            trade_type__in=['purchase', 'sale'],
        )
        .order_by('-transaction_date', '-amount_high')
        .first()
    )
    if trade is None:
        return None
    return 'buy' if trade.trade_type == 'purchase' else 'sell'


def _get_gov_award_boost(ticker: str, config) -> float:
    """
    Return the confidence boost (in percentage points) if a government award
    exists for *ticker* within config.gov_awards_lookback_days, else 0.0.
    """
    import datetime
    from market.models import GovAward

    cutoff = datetime.date.today() - datetime.timedelta(days=config.gov_awards_lookback_days)
    has_award = GovAward.objects.filter(ticker=ticker, award_date__gte=cutoff).exists()
    if has_award:
        return float(config.gov_awards_confidence_boost)
    return 0.0


def generate_and_route_signals():
    """
    For every active symbol (or watchlist subset if configured):
    1. Pre-screen by momentum and volume to reduce the candidate set.
    2. Load bar history from the DB.
    3. Run the LightGBM agent to produce a signal.
    4. Persist the Signal record.
    5. Run the risk engine; if approved, execute the order.

    An empty watchlist in StrategyConfig means "all active symbols."
    """
    from market.models import Symbol
    from market.services.alpaca import bars_as_dataframe
    from orders.executor import execute_signal
    from orders.models import Order, PortfolioSnapshot
    from strategy.agent import load_model, predict
    from strategy.models import Signal
    from strategy.risk import RiskEngine, get_active_config
    try:
        config = get_active_config()

        # Use watchlist if populated; otherwise scan all active symbols.
        if config.watchlist:
            tickers = [t for t in config.watchlist if Symbol.objects.filter(ticker=t, active=True).exists()]
        else:
            tickers = list(Symbol.objects.filter(active=True).values_list('ticker', flat=True))

        snapshot = PortfolioSnapshot.objects.order_by('-created_at').first()
    except OperationalError:
        logger.warning('DB not ready; skipping generate_and_route_signals')
        return

    if snapshot is None:
        logger.warning('No portfolio snapshot available; skipping signal generation')
        return

    if not tickers:
        logger.info('No active symbols to process; run populate_universe first')
        return

    logger.info('Candidate symbols before pre-screen: %d', len(tickers))
    tickers, bar_cache = _prescreen(tickers)

    # Load model once — avoids a pickle.load() disk read on every ticker.
    model = load_model()

    # SPY benchmark for spy_relative feature. Falls back gracefully if SPY
    # bars are not in the DB (spy_relative will be 0 for all predictions).
    spy_returns = None
    try:
        spy_df = bars_as_dataframe('SPY')
        if spy_df is not None and not spy_df.empty:
            spy_returns = spy_df['close'].pct_change(1, fill_method=None)
    except Exception:
        pass

    # Regime gate — fetch today's VIX regime once for the whole ticker loop.
    import datetime as _dt
    from market.models import MarketRegime
    regime_obj = MarketRegime.objects.filter(date=_dt.date.today()).first()
    current_regime = regime_obj.regime if regime_obj else 'normal'
    regime_max_position_pct = float(config.max_position_pct)
    regime_min_confidence_boost = 0.0
    if current_regime == 'extreme':
        regime_max_position_pct = regime_max_position_pct / 2
        logger.info('VIX extreme regime: halving max_position_pct to %.2f%%', regime_max_position_pct)
    elif current_regime == 'high':
        regime_max_position_pct = regime_max_position_pct / 2
        regime_min_confidence_boost = 10.0
        logger.info('VIX high regime: halving position size, +10%% confidence required')

    risk_engine = RiskEngine(config)

    for ticker in tickers:
        try:
            df = bar_cache.get(ticker)
            if df is None:
                df = bars_as_dataframe(ticker)
            if df is None or df.empty or len(df) < MIN_BARS_REQUIRED:
                logger.info('Insufficient bars for %s; skipping', ticker)
                continue

            # Fetch hourly bars for intraday features (None if unavailable).
            from market.models import Bar
            hourly_df = bars_as_dataframe(ticker, timeframe=Bar.TIMEFRAME_1H)

            result = predict(df, model=model, spy_returns=spy_returns, hourly_df=hourly_df)

            # --- Regime gate ---
            # In extreme VIX: skip all LONG signals entirely.
            if current_regime == 'extreme' and result['direction'] == Signal.LONG:
                logger.info('%s: LONG suppressed — VIX extreme regime', ticker)
                continue
            # In high VIX: require extra confidence.
            if current_regime in ('extreme', 'high') and regime_min_confidence_boost > 0:
                required = float(config.min_confidence) + regime_min_confidence_boost
                if result['confidence'] < required and result['direction'] != Signal.HOLD:
                    logger.info(
                        '%s: signal suppressed — regime requires %.1f%% confidence, got %.1f%%',
                        ticker, required, result['confidence'],
                    )
                    continue

            # --- Congress mode gate ---
            if config.congress_mode:
                congress_signal = _get_congress_signal(ticker, config)
                if congress_signal is not None:
                    if congress_signal == 'buy' and result['direction'] == Signal.SHORT:
                        logger.info('%s: SHORT suppressed — congress BUY alignment', ticker)
                        result = {**result, 'direction': Signal.HOLD}
                    elif congress_signal == 'sell' and result['direction'] == Signal.LONG:
                        logger.info('%s: LONG suppressed — congress SELL alignment', ticker)
                        result = {**result, 'direction': Signal.HOLD}

            # --- News sentiment gate ---
            # If today's sentiment is strongly negative and the model says LONG,
            # skip. If strongly positive and model says SHORT, skip.
            # Threshold ±0.3 keeps neutral news out of the filter entirely.
            sentiment_score = _get_today_sentiment(ticker)
            if sentiment_score is not None:
                STRONG = 0.3
                if result['direction'] == Signal.LONG and sentiment_score < -STRONG:
                    logger.info(
                        '%s: LONG signal suppressed — negative news sentiment (%.3f)',
                        ticker, sentiment_score,
                    )
                    continue
                if result['direction'] == Signal.SHORT and sentiment_score > STRONG:
                    logger.info(
                        '%s: SHORT signal suppressed — positive news sentiment (%.3f)',
                        ticker, sentiment_score,
                    )
                    continue

            # --- Government awards confidence boost ---
            # If gov_awards_mode is enabled and a recent award exists, bump the
            # confidence on LONG signals. Does not affect SHORT or HOLD.
            if config.gov_awards_mode and result['direction'] == Signal.LONG:
                boost = _get_gov_award_boost(ticker, config)
                if boost > 0:
                    new_conf = min(result['confidence'] + boost, 100.0)
                    logger.info(
                        '%s: gov award boost +%.1f%% → confidence %.1f%% → %.1f%%',
                        ticker, boost, result['confidence'], new_conf,
                    )
                    result = {**result, 'confidence': new_conf}

            # --- Signal-based exit (reversal) ---
            # If the model has flipped direction on a symbol we already hold,
            # close the existing position before entering the new one.
            if result['direction'] != Signal.HOLD:
                try:
                    from orders.models import Position
                    from orders.executor import close_position_for_reversal
                    existing = Position.objects.get(symbol=ticker)
                    existing_is_long = float(existing.qty) > 0
                    signal_is_long = result['direction'] == Signal.LONG
                    if existing_is_long != signal_is_long:
                        logger.info(
                            '%s: reversing position (existing %s → new %s)',
                            ticker,
                            'LONG' if existing_is_long else 'SHORT',
                            result['direction'],
                        )
                        closed = close_position_for_reversal(ticker, existing)
                        if closed is None:
                            logger.warning('%s: reversal close failed; skipping new signal', ticker)
                            continue
                        # Remove the local Position record so the risk engine
                        # does not see a stale position for this symbol.
                        existing.delete()
                except Position.DoesNotExist:
                    pass  # No existing position, normal entry

            signal = Signal.objects.create(
                symbol=ticker,
                direction=result['direction'],
                confidence=result['confidence'],
                features={
                    **result['features'],
                    'sentiment_score': sentiment_score,
                    'shap_top3': result.get('shap_top3', []),
                },
            )

            approved, reason = risk_engine.check(signal, snapshot)

            if not approved:
                signal.blocked_reason = reason
                signal.save(update_fields=['blocked_reason'])

                # Record a blocked order for full audit trail.
                Order.objects.create(
                    signal=signal,
                    symbol=ticker,
                    side=Order.BUY if signal.direction == Signal.LONG else Order.SELL,
                    qty=0,
                    status=Order.BLOCKED,
                    blocked_reason=reason,
                )
                continue

            execute_signal(signal, snapshot, regime_max_position_pct, signal.confidence)

        except Exception:
            logger.exception('Error processing signal for %s', ticker)


def reset_trading_halt():
    """
    Reset the trading_halted flag on all StrategyConfig records.
    Runs at 09:29 ET Mon-Fri (1 minute before market open) so any halt
    triggered by the previous day's loss cap is cleared automatically.
    """
    from django.db.utils import OperationalError

    from strategy.models import StrategyConfig

    try:
        updated = StrategyConfig.objects.filter(
            trading_halted=True
        ).update(trading_halted=False)
        if updated:
            logger.info(
                'Reset trading_halted on %d config(s)', updated
            )
    except OperationalError:
        logger.warning('DB not ready; skipping reset_trading_halt')


def select_watchlist(
    top_n: int = 50,
    min_confidence: float = 55.0,
):
    """
    Score every active symbol through the model and update StrategyConfig.watchlist
    to the top_n tickers with the highest directional confidence (LONG or SHORT).

    Symbols with fewer than MIN_BARS_REQUIRED bars are skipped.
    Only tickers where confidence >= min_confidence are considered.

    Runs after retrain on Fridays and each weekday morning before open so
    the watchlist stays current without manual intervention.
    """
    from market.models import Symbol
    from market.services.alpaca import bars_as_dataframe
    from strategy.agent import load_model, predict
    from strategy.risk import get_active_config

    try:
        config = get_active_config()
        tickers = list(Symbol.objects.filter(active=True).values_list('ticker', flat=True))
    except OperationalError:
        logger.warning('DB not ready; skipping select_watchlist')
        return

    if not tickers:
        logger.info('No active symbols found; skipping select_watchlist')
        return

    model = load_model()
    if model is None:
        logger.warning('No trained model found; skipping select_watchlist')
        return

    spy_returns = None
    try:
        spy_df = bars_as_dataframe('SPY')
        if spy_df is not None and not spy_df.empty:
            spy_returns = spy_df['close'].pct_change(1, fill_method=None)
    except Exception:
        pass

    scores: list[tuple[float, str]] = []

    for ticker in tickers:
        try:
            df = bars_as_dataframe(ticker)
            if df is None or df.empty or len(df) < MIN_BARS_REQUIRED:
                continue
            result = predict(df, model=model, spy_returns=spy_returns)
            if result['direction'] == 'HOLD':
                continue
            if result['confidence'] >= min_confidence:
                scores.append((result['confidence'], ticker))
        except Exception:
            logger.debug('select_watchlist skipped %s due to error', ticker, exc_info=True)

    scores.sort(reverse=True)
    new_watchlist = [ticker for _, ticker in scores[:top_n]]

    config.watchlist = new_watchlist
    config.save(update_fields=['watchlist'])

    logger.info(
        'select_watchlist: updated watchlist to %d symbols (from %d candidates, min_conf=%.1f%%)',
        len(new_watchlist), len(scores), min_confidence,
    )


def retrain_model():
    """
    Weekly retrain job: re-runs train_model management command using the
    current watchlist / active symbols. Runs Saturday morning (configured in
    config/scheduler.py). Stdout/stderr are captured and forwarded to the
    logger so they appear in the app log rather than being silently dropped.
    """
    import subprocess
    import sys

    from django.conf import settings

    from strategy.risk import get_active_config

    logger.info('Starting weekly model retrain...')
    try:
        result = subprocess.run(
            [sys.executable, 'manage.py', 'train_model'],
            cwd=str(settings.BASE_DIR),
            capture_output=True,
            text=True,
            timeout=7200,  # 2-hour hard cap
        )
        if result.returncode == 0:
            logger.info('Weekly retrain completed:\n%s', result.stdout[-3000:])
            # Reset the outcome counter now that we've incorporated recent outcomes.
            try:
                config = get_active_config()
                config.outcomes_since_retrain = 0
                config.save(update_fields=['outcomes_since_retrain'])
            except Exception:
                logger.warning('Could not reset outcomes_since_retrain after retrain')
        else:
            logger.error(
                'Weekly retrain exited with code %d:\n%s',
                result.returncode,
                result.stderr[-3000:],
            )
    except subprocess.TimeoutExpired:
        logger.error('Weekly retrain exceeded 2-hour timeout and was killed')
    except Exception:
        logger.exception('retrain_model job raised an unexpected exception')
