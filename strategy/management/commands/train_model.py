"""
Management command: train_model

Downloads historical daily bars via yfinance (no API key needed) for the symbols
in the active StrategyConfig watchlist, then trains a LightGBM model and saves it.

Usage:
    python manage.py train_model
    python manage.py train_model --symbols AAPL TSLA MSFT --years 5
"""

import logging
from datetime import date, timedelta

import pandas as pd
import yfinance as yf
from django.core.management.base import BaseCommand

from strategy.agent import train
from strategy.risk import get_active_config

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Train the LightGBM signal model on historical data.'

    def add_arguments(self, parser):
        parser.add_argument(
            '--symbols',
            nargs='+',
            help='Ticker symbols to train on (default: watchlist in StrategyConfig)',
        )
        parser.add_argument(
            '--years',
            type=int,
            default=3,
            help='Years of historical data to use (default: 3)',
        )
        parser.add_argument(
            '--rounds',
            type=int,
            default=300,
            help='LightGBM boosting rounds (default: 300)',
        )

    def handle(self, *args, **options):
        symbols = options['symbols']
        if not symbols:
            config = get_active_config()
            if config.watchlist:
                symbols = config.watchlist
            else:
                from market.models import Symbol
                symbols = list(Symbol.objects.filter(active=True).values_list('ticker', flat=True))

        if not symbols:
            self.stderr.write('No symbols specified and watchlist is empty. Aborting.')
            return

        years = options['years']
        rounds = options['rounds']
        start = (date.today() - timedelta(days=years * 365)).strftime('%Y-%m-%d')
        end = date.today().strftime('%Y-%m-%d')

        self.stdout.write(f'Downloading {years}y of daily bars for: {", ".join(symbols)}')

        frames = []
        for ticker in symbols:
            self.stdout.write(f'  {ticker}...', ending=' ')
            df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if df is None or df.empty:
                self.stdout.write(self.style.WARNING('no data'))
                continue
            df.columns = [c.lower() for c in df.columns]
            frames.append(df)
            self.stdout.write(self.style.SUCCESS(f'{len(df)} bars'))

        if not frames:
            self.stderr.write('No data downloaded. Aborting.')
            return

        combined = pd.concat(frames).sort_index()
        combined = combined[~combined.index.duplicated(keep='last')]

        self.stdout.write(f'Training on {len(combined)} total bars...')

        model = train(combined, num_boost_round=rounds)

        importance = dict(zip(model.feature_name(), model.feature_importance()))
        top = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]

        self.stdout.write(self.style.SUCCESS('Model trained and saved.'))
        self.stdout.write('Top 5 features by importance:')
        for feat, score in top:
            self.stdout.write(f'  {feat}: {score}')
