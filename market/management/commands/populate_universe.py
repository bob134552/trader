"""
Management command: populate_universe

Fetches all tradeable US equity assets from Alpaca and adds qualifying
symbols to the Symbol table. Runs filters so the model only sees liquid,
reasonably-priced stocks.

Filters (all adjustable via CLI flags):
  --min-price    Minimum share price  (default: $5  — avoids penny stocks)
  --min-volume   Minimum 30-day avg daily volume (default: 500,000)
  --max-symbols  Cap on total symbols added (default: 200)

Usage:
    python manage.py populate_universe
    python manage.py populate_universe --min-price 10 --min-volume 1000000 --max-symbols 100
    python manage.py populate_universe --deactivate-missing
"""

import logging
from decimal import Decimal

import yfinance as yf
from alpaca.trading import TradingClient
from alpaca.trading.enums import AssetClass, AssetStatus
from alpaca.trading.requests import GetAssetsRequest
from django.core.management.base import BaseCommand

from market.models import Symbol

logger = logging.getLogger(__name__)

DEFAULT_MIN_PRICE = 5.0
DEFAULT_MIN_VOLUME = 500_000
DEFAULT_MAX_SYMBOLS = 200


class Command(BaseCommand):
    help = (
        'Scan Alpaca for tradeable US equities and populate the Symbol table. '
        'Applies price and volume filters to keep only liquid stocks.'
    )

    def add_arguments(self, parser):
        parser.add_argument(
            '--min-price',
            type=float,
            default=DEFAULT_MIN_PRICE,
            help=f'Minimum share price (default: ${DEFAULT_MIN_PRICE})',
        )
        parser.add_argument(
            '--min-volume',
            type=int,
            default=DEFAULT_MIN_VOLUME,
            help=f'Minimum 30-day avg daily volume (default: {DEFAULT_MIN_VOLUME:,})',
        )
        parser.add_argument(
            '--max-symbols',
            type=int,
            default=DEFAULT_MAX_SYMBOLS,
            help=f'Maximum symbols to add (default: {DEFAULT_MAX_SYMBOLS})',
        )
        parser.add_argument(
            '--deactivate-missing',
            action='store_true',
            help='Deactivate any Symbol records not found in the current scan',
        )

    def handle(self, *args, **options):
        import os

        api_key = os.environ.get('ALPACA_API_KEY', '')
        secret_key = os.environ.get('ALPACA_SECRET_KEY', '')

        if not api_key or not secret_key:
            self.stderr.write(
                self.style.ERROR('ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in .env')
            )
            return

        paper = os.environ.get('ALPACA_PAPER', 'True').lower() == 'true'
        client = TradingClient(api_key, secret_key, paper=paper)

        self.stdout.write('Fetching tradeable US equity assets from Alpaca...')

        request = GetAssetsRequest(
            asset_class=AssetClass.US_EQUITY,
            status=AssetStatus.ACTIVE,
        )
        assets = client.get_all_assets(request)

        # Keep only assets that are tradeable and not OTC.
        candidates = [
            a for a in assets
            if a.tradable and not a.easy_to_borrow is False and '/' not in a.symbol
        ]

        self.stdout.write(f'  {len(candidates)} tradeable equities found.')
        self.stdout.write(
            f'Applying filters: price >= ${options["min_price"]}, '
            f'avg volume >= {options["min_volume"]:,}, '
            f'max {options["max_symbols"]} symbols...'
        )

        qualified = _screen_candidates(
            candidates=[a.symbol for a in candidates],
            min_price=options['min_price'],
            min_volume=options['min_volume'],
            max_symbols=options['max_symbols'],
            stdout=self.stdout,
        )

        added = 0
        updated = 0
        qualified_tickers = set()

        for ticker, name in qualified:
            qualified_tickers.add(ticker)
            _, created = Symbol.objects.update_or_create(
                ticker=ticker,
                defaults={'name': name, 'active': True},
            )
            if created:
                added += 1
            else:
                updated += 1

        if options['deactivate_missing']:
            deactivated = Symbol.objects.exclude(ticker__in=qualified_tickers).update(active=False)
            self.stdout.write(f'  Deactivated {deactivated} symbols no longer in universe.')

        self.stdout.write(
            self.style.SUCCESS(
                f'\nDone. Added {added} new symbols, updated {updated} existing. '
                f'Total active: {Symbol.objects.filter(active=True).count()}'
            )
        )


def _screen_candidates(
    candidates: list[str],
    min_price: float,
    min_volume: int,
    max_symbols: int,
    stdout,
) -> list[tuple[str, str]]:
    """
    Download summary info for candidates in batches via yfinance and apply filters.

    Returns a list of (ticker, name) tuples for qualifying stocks.
    """
    qualified = []
    batch_size = 100

    for i in range(0, len(candidates), batch_size):
        batch = candidates[i:i + batch_size]
        stdout.write(
            f'  Screening batch {i // batch_size + 1} / {-(-len(candidates) // batch_size)}...',
            ending='\r',
        )

        try:
            tickers_obj = yf.Tickers(' '.join(batch))
            for ticker in batch:
                if len(qualified) >= max_symbols:
                    break
                try:
                    info = tickers_obj.tickers[ticker].fast_info
                    price = getattr(info, 'last_price', None) or 0
                    volume = getattr(info, 'three_month_average_volume', None) or 0
                    name = getattr(info, 'currency', '') and ticker  # fallback to ticker

                    # Try to get full name from regular info (slower but more complete).
                    try:
                        full_info = tickers_obj.tickers[ticker].info
                        name = full_info.get('longName') or full_info.get('shortName') or ticker
                    except Exception:
                        name = ticker

                    if price >= min_price and volume >= min_volume:
                        qualified.append((ticker, name))
                except Exception:
                    pass  # Skip any ticker that fails info lookup
        except Exception as exc:
            logger.warning('Batch screening error: %s', exc)

    stdout.write('')  # clear the carriage-return line
    return qualified[:max_symbols]
