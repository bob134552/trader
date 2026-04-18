"""
Scheduled task: sync open positions and record a portfolio snapshot from Alpaca.
Runs every 5 minutes during market hours (configured in config/scheduler.py).
"""

import logging
import os

from django.db.utils import OperationalError

logger = logging.getLogger(__name__)


def sync_positions_and_snapshot():
    """
    Pull current positions and account details from Alpaca.
    Update Position records and write a new PortfolioSnapshot.
    """
    from alpaca.trading import TradingClient

    from orders.models import PortfolioSnapshot, Position

    api_key = os.environ.get('ALPACA_API_KEY', '')
    secret_key = os.environ.get('ALPACA_SECRET_KEY', '')

    if not api_key or not secret_key:
        logger.warning('Alpaca credentials not configured; skipping position sync')
        return

    paper = os.environ.get('ALPACA_PAPER', 'True').lower() == 'true'

    try:
        client = TradingClient(api_key, secret_key, paper=paper)

        account = client.get_account()
        positions = client.get_all_positions()

        # Remove positions that are no longer open.
        open_symbols = {p.symbol for p in positions}
        try:
            closed_symbols = list(
                Position.objects.exclude(symbol__in=open_symbols).values_list('symbol', flat=True)
            )
            Position.objects.exclude(symbol__in=open_symbols).delete()
            _record_signal_outcomes(closed_symbols)
        except OperationalError:
            logger.warning('DB not ready; skipping position sync')
            return

        for pos in positions:
            Position.objects.update_or_create(
                symbol=pos.symbol,
                defaults={
                    'qty': pos.qty,
                    'avg_entry_price': pos.avg_entry_price,
                    'current_price': pos.current_price,
                    'unrealized_pnl': pos.unrealized_pl,
                },
            )

        daily_pnl = float(account.equity or 0) - float(account.last_equity or 0)
        PortfolioSnapshot.objects.create(
            cash=float(account.cash),
            equity=float(account.equity),
            buying_power=float(account.buying_power),
            daily_pnl=daily_pnl,
        )

        logger.info(
            'Position sync complete: %d positions, equity $%s',
            len(positions), account.equity,
        )

    except Exception:
        logger.exception('Failed to sync positions from Alpaca')


def _record_signal_outcomes(closed_symbols: list[str]) -> None:
    """
    For each symbol whose position just closed, find the most recent acted-on
    Signal without an outcome and mark it win/loss based on fill prices.

    A LONG signal is a win if exit_price > entry_price; SHORT is a win if
    exit_price < entry_price.
    """
    if not closed_symbols:
        return

    from orders.models import Order
    from strategy.models import Signal

    for symbol in closed_symbols:
        # Find the most recent acted-on signal with no outcome yet.
        signal = (
            Signal.objects
            .filter(symbol=symbol, acted_on=True, outcome__isnull=True)
            .order_by('-created_at')
            .first()
        )
        if signal is None:
            continue

        # Find the entry fill (buy for LONG, sell for SHORT).
        entry_side = Order.BUY if signal.direction == Signal.LONG else Order.SELL
        entry_order = (
            Order.objects
            .filter(signal=signal, side=entry_side, status=Order.FILLED)
            .order_by('created_at')
            .first()
        )
        if entry_order is None or entry_order.filled_price is None:
            continue

        # Find the closing fill (opposite side, same symbol, after entry).
        exit_side = Order.SELL if signal.direction == Signal.LONG else Order.BUY
        exit_order = (
            Order.objects
            .filter(
                symbol=symbol,
                side=exit_side,
                status=Order.FILLED,
                created_at__gt=entry_order.created_at,
            )
            .order_by('-created_at')
            .first()
        )
        if exit_order is None or exit_order.filled_price is None:
            continue

        entry = float(entry_order.filled_price)
        exit_ = float(exit_order.filled_price)

        if signal.direction == Signal.LONG:
            outcome = Signal.WIN if exit_ > entry else Signal.LOSS
        else:
            outcome = Signal.WIN if exit_ < entry else Signal.LOSS

        signal.outcome = outcome
        signal.entry_price = entry_order.filled_price
        signal.exit_price = exit_order.filled_price
        signal.save(update_fields=['outcome', 'entry_price', 'exit_price'])
        logger.info(
            'Signal %d (%s %s) closed as %s (entry=%.4f exit=%.4f)',
            signal.pk, symbol, signal.direction, outcome, entry, exit_,
        )
