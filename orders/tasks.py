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
            Position.objects.exclude(symbol__in=open_symbols).delete()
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
