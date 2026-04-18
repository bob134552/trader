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

        # Update fill status for any pending orders before we check outcomes.
        _poll_pending_orders(client)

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


def _poll_pending_orders(client) -> None:
    """
    Check every PENDING order that has a broker_order_id against Alpaca.
    Updates Order.status and Order.filled_price for any that have since
    filled, been cancelled, or been rejected by the broker.

    For newly filled entry orders (those linked to a Signal), also submits
    a broker-side trailing stop at the configured stop_loss_pct so the
    position is protected even if the server goes down.
    """
    from orders.models import Order

    pending_qs = list(
        Order.objects
        .filter(status=Order.PENDING)
        .exclude(broker_order_id='')
    )
    if not pending_qs:
        return

    try:
        from strategy.risk import get_active_config
        stop_loss_pct = float(get_active_config().stop_loss_pct)
    except Exception:
        stop_loss_pct = 2.0

    for order_record in pending_qs:
        try:
            broker_order = client.get_order_by_id(
                order_record.broker_order_id
            )
        except Exception:
            logger.warning(
                'Could not fetch order %s from Alpaca',
                order_record.broker_order_id,
            )
            continue

        broker_status = (
            broker_order.status.value
            if hasattr(broker_order.status, 'value')
            else str(broker_order.status)
        )

        if broker_status in ('filled', 'partially_filled'):
            filled_price = (
                float(broker_order.filled_avg_price)
                if broker_order.filled_avg_price
                else None
            )
            order_record.status = Order.FILLED
            order_record.filled_price = filled_price
            order_record.save(
                update_fields=['status', 'filled_price', 'updated_at']
            )
            logger.info(
                'Order %s for %s filled at %s',
                order_record.broker_order_id,
                order_record.symbol,
                filled_price,
            )

            # Submit a trailing stop for entry orders only.
            # Entry orders are linked to a Signal; stop orders we create
            # have signal=None so they are never re-processed here.
            if (
                stop_loss_pct > 0
                and filled_price is not None
                and order_record.signal_id is not None
            ):
                _submit_trailing_stop(
                    client=client,
                    order_record=order_record,
                    filled_qty=float(
                        broker_order.filled_qty or 0
                    ),
                    trail_percent=stop_loss_pct,
                )

        elif broker_status in ('canceled', 'expired'):
            order_record.status = Order.CANCELLED
            order_record.save(update_fields=['status', 'updated_at'])
            logger.info(
                'Order %s for %s %s',
                order_record.broker_order_id,
                order_record.symbol,
                broker_status,
            )

        elif broker_status == 'rejected':
            order_record.status = Order.REJECTED
            order_record.save(update_fields=['status', 'updated_at'])
            logger.info(
                'Order %s for %s rejected by broker',
                order_record.broker_order_id,
                order_record.symbol,
            )


def _submit_trailing_stop(
    client,
    order_record,
    filled_qty: float,
    trail_percent: float,
) -> None:
    """
    Submit a broker-side trailing stop order for a newly filled entry.

    The stop is on the opposite side: SELL to protect a LONG, BUY to
    protect a SHORT. Uses GTC so it persists until triggered or cancelled.

    The resulting Order record has signal=None so _poll_pending_orders
    will not attempt to attach a second trailing stop when it eventually
    fills or is cancelled.
    """
    from alpaca.trading.enums import OrderSide as AlpacaSide, TimeInForce
    from alpaca.trading.requests import TrailingStopOrderRequest

    from orders.models import Order

    exit_side = (
        AlpacaSide.SELL
        if order_record.side == Order.BUY
        else AlpacaSide.BUY
    )
    qty = max(int(filled_qty), 1)

    try:
        broker_stop = client.submit_order(
            TrailingStopOrderRequest(
                symbol=order_record.symbol,
                qty=qty,
                side=exit_side,
                time_in_force=TimeInForce.GTC,
                trail_percent=trail_percent,
            )
        )
        Order.objects.create(
            signal=None,
            symbol=order_record.symbol,
            side=(
                Order.SELL
                if exit_side == AlpacaSide.SELL
                else Order.BUY
            ),
            qty=qty,
            status=Order.PENDING,
            broker_order_id=str(broker_stop.id),
            blocked_reason=f'Trailing stop {trail_percent:.1f}%',
        )
        logger.info(
            'Trailing stop submitted for %s: %.1f%% trail (id: %s)',
            order_record.symbol, trail_percent, broker_stop.id,
        )
    except Exception:
        logger.exception(
            'Failed to submit trailing stop for %s',
            order_record.symbol,
        )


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
