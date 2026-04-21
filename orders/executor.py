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
from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

from orders.models import Order, PortfolioSnapshot, Position
from strategy.models import Signal

logger = logging.getLogger(__name__)

_trading_client: TradingClient | None = None


def _get_trading_client(force_paper: bool = False) -> TradingClient:
    global _trading_client
    # Reset cached client if shadow mode state may have changed.
    # Shadow mode forces paper=True regardless of ALPACA_PAPER env var.
    api_key = os.environ['ALPACA_API_KEY']
    secret_key = os.environ['ALPACA_SECRET_KEY']
    paper = os.environ.get('ALPACA_PAPER', 'True').lower() == 'true'
    if not paper and not force_paper:
        try:
            from strategy.risk import get_active_config
            cfg = get_active_config()
            if cfg.shadow_mode:
                force_paper = True
        except Exception:
            pass
    use_paper = paper or force_paper
    if _trading_client is None:
        _trading_client = TradingClient(api_key, secret_key, paper=use_paper)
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

        # Phase 4a: use limit orders if configured.
        use_limit = False
        limit_price = None
        try:
            from strategy.risk import get_active_config
            cfg = get_active_config()
            if cfg.use_limit_orders:
                from market.services.alpaca import get_latest_price
                current_price = get_latest_price(signal.symbol)
                if current_price and current_price > 0:
                    slippage = float(cfg.limit_slippage_pct) / 100
                    if side == OrderSide.BUY:
                        limit_price = round(current_price * (1 + slippage), 2)
                    else:
                        limit_price = round(current_price * (1 - slippage), 2)
                    use_limit = True
        except Exception:
            pass

        if use_limit and limit_price:
            broker_order = client.submit_order(
                LimitOrderRequest(
                    symbol=signal.symbol,
                    qty=qty,
                    side=side,
                    limit_price=limit_price,
                    time_in_force=TimeInForce.DAY,
                )
            )
        else:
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


def close_position_for_reversal(
    symbol: str,
    existing_position: Position,
    qty: int | None = None,
) -> Order | None:
    """
    Close an existing position (fully or partially) by submitting a market order.

    When qty is None the entire position is closed (reversal). Pass an explicit
    qty for partial take-profit exits (Phase 4b). The Position record is only
    deleted when the full qty is closed.
    Returns the Order record on success, or None if the close failed.
    """
    full_qty = abs(int(float(existing_position.qty)))
    qty = qty if qty is not None else full_qty
    qty = min(qty, full_qty)  # never exceed actual holding
    if qty < 1:
        return None

    # Existing long → sell to close; existing short → buy to cover.
    qty_is_positive = float(existing_position.qty) > 0
    close_side = OrderSide.SELL if qty_is_positive else OrderSide.BUY

    order_record = Order.objects.create(
        signal=None,
        symbol=symbol,
        side=Order.SELL if close_side == OrderSide.SELL else Order.BUY,
        qty=qty,
        status=Order.PENDING,
        blocked_reason='Reversal close',
    )

    try:
        client = _get_trading_client()
        broker_order = client.submit_order(
            MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=close_side,
                time_in_force=TimeInForce.DAY,
            )
        )
        order_record.broker_order_id = str(broker_order.id)
        order_record.save(update_fields=['broker_order_id', 'updated_at'])
        logger.info(
            'Reversal close submitted: %s %s x%d (broker id: %s)',
            close_side.value, symbol, qty, broker_order.id,
        )
    except Exception:
        order_record.status = Order.REJECTED
        order_record.blocked_reason = 'Reversal close — broker rejected'
        order_record.save(update_fields=['status', 'blocked_reason', 'updated_at'])
        logger.exception('Reversal close failed for %s', symbol)
        return None

    return order_record
