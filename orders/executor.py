"""
Order executor: routes approved signals to Alpaca and records results in the DB.

Flow:
    signal -> RiskEngine.check() -> (approved) -> calculate_qty()
           -> submit to Alpaca -> record Order -> update Signal.acted_on
"""

import logging
import os

from alpaca.trading import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from orders.models import Order, PortfolioSnapshot, Position
from strategy.models import Signal

logger = logging.getLogger(__name__)

_trading_client: TradingClient | None = None


def _get_trading_client() -> TradingClient:
    global _trading_client
    if _trading_client is None:
        api_key = os.environ['ALPACA_API_KEY']
        secret_key = os.environ['ALPACA_SECRET_KEY']
        paper = os.environ.get('ALPACA_PAPER', 'True').lower() == 'true'
        _trading_client = TradingClient(api_key, secret_key, paper=paper)
    return _trading_client


def calculate_qty(
    signal: Signal,
    snapshot: PortfolioSnapshot,
    max_position_pct: float,
    confidence: float = 100.0,
) -> int:
    """
    Calculate how many whole shares to buy/sell based on available equity,
    the configured max_position_pct, and the signal's confidence score.

    Position size is scaled linearly by confidence so a 60% confident signal
    allocates 60% of the max allowed capital, reducing exposure on weak signals.

    Returns 0 if price data is unavailable or the resulting qty would be < 1.
    """
    from market.services.alpaca import get_latest_price

    price = get_latest_price(signal.symbol)
    if not price or price <= 0:
        return 0

    equity = float(snapshot.equity)
    # Scale the allocation by confidence (clamped to [0, 1]).
    confidence_scalar = min(max(confidence / 100.0, 0.0), 1.0)
    max_value = equity * (max_position_pct / 100) * confidence_scalar

    # Account for any existing position value.
    try:
        existing = Position.objects.get(symbol=signal.symbol)
        existing_value = float(existing.qty) * float(existing.current_price)
        max_value = max(0.0, max_value - existing_value)
    except Position.DoesNotExist:
        pass

    qty = int(max_value / price)
    return qty


def execute_signal(
    signal: Signal,
    snapshot: PortfolioSnapshot,
    max_position_pct: float,
    confidence: float = 100.0,
) -> Order:
    """
    Submit a market order for an approved signal.

    Records the Order regardless of broker outcome (status will reflect the result).
    Marks signal.acted_on = True on success.
    Order is left PENDING after submission; actual fill confirmation comes
    asynchronously from the broker (via order status polling or webhooks).
    """
    qty = calculate_qty(signal, snapshot, max_position_pct, confidence)

    if qty < 1:
        order = Order.objects.create(
            signal=signal,
            symbol=signal.symbol,
            side=Order.BUY if signal.direction == Signal.LONG else Order.SELL,
            qty=0,
            status=Order.REJECTED,
            blocked_reason='Calculated quantity is 0 (insufficient equity or missing price)',
        )
        return order

    side = OrderSide.BUY if signal.direction == Signal.LONG else OrderSide.SELL

    order_record = Order.objects.create(
        signal=signal,
        symbol=signal.symbol,
        side=Order.BUY if side == OrderSide.BUY else Order.SELL,
        qty=qty,
        status=Order.PENDING,
    )

    try:
        client = _get_trading_client()
        broker_order = client.submit_order(
            MarketOrderRequest(
                symbol=signal.symbol,
                qty=qty,
                side=side,
                time_in_force=TimeInForce.DAY,
            )
        )
        order_record.broker_order_id = str(broker_order.id)
        # Leave as PENDING: market orders fill asynchronously at execution.
        # A separate polling task or broker webhook should update to FILLED
        # and populate filled_price once the order is confirmed.
        order_record.save(update_fields=['broker_order_id', 'updated_at'])

        signal.acted_on = True
        signal.save(update_fields=['acted_on'])

        logger.info(
            'Order submitted: %s %s x%d (broker id: %s)',
            side.value, signal.symbol, qty, broker_order.id,
        )

    except Exception:
        order_record.status = Order.REJECTED
        order_record.blocked_reason = 'Broker rejected order'
        order_record.save(update_fields=['status', 'blocked_reason', 'updated_at'])
        logger.exception('Broker order failed for %s', signal.symbol)

    return order_record
