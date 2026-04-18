"""
Management command: backfill_bars

Downloads historical daily bars from Alpaca for all active symbols (or a
specified subset) and upserts them into the Bar table.

Usage:
    python manage.py backfill_bars
    python manage.py backfill_bars --days 90
    python manage.py backfill_bars --symbols AAPL TSLA --days 365
"""

import logging
from datetime import date, timedelta

from django.core.management.base import BaseCommand

from market.models import Symbol
from market.services.alpaca import sync_daily_bars

logger = logging.getLogger(__name__)

DEFAULT_DAYS = 180


class Command(BaseCommand):
    help = 'Backfill historical daily bars from Alpaca for active symbols.'

    def add_arguments(self, parser):
        parser.add_argument(
            '--symbols',
            nargs='+',
            help='Tickers to backfill (default: all active symbols)',
        )
        parser.add_argument(
            '--days',
            type=int,
            default=DEFAULT_DAYS,
            help=f'Number of calendar days to look back (default: {DEFAULT_DAYS})',
        )

    def handle(self, *args, **options):
        tickers = options['symbols']
        if not tickers:
            tickers = list(
                Symbol.objects.filter(active=True)
                .values_list('ticker', flat=True)
                .order_by('ticker')
            )

        if not tickers:
            self.stderr.write('No active symbols found. Run populate_universe first.')
            return

        start = date.today() - timedelta(days=options['days'])
        end = date.today()

        self.stdout.write(
            f'Backfilling {options["days"]}d of daily bars for {len(tickers)} symbols '
            f'({start} -> {end})...'
        )

        total = 0
        errors = 0
        for ticker in tickers:
            self.stdout.write(f'  {ticker}...', ending=' ')
            self.stdout.flush()
            try:
                count = sync_daily_bars(ticker, start=start, end=end)
                self.stdout.write(self.style.SUCCESS(f'{count} new bars'))
                total += count
            except Exception as exc:
                self.stdout.write(self.style.ERROR(f'ERROR: {exc}'))
                logger.exception('backfill_bars failed for %s', ticker)
                errors += 1

        self.stdout.write(
            self.style.SUCCESS(
                f'\nDone. {total:,} bars inserted across {len(tickers) - errors} symbols '
                f'({errors} errors).'
            )
        )
