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

from strategy.agent import LABEL_THRESHOLD, train
from strategy.indicators import FEATURE_COLS, MIN_BARS, add_indicators
from strategy.risk import get_active_config

logger = logging.getLogger(__name__)


def _load_feedback_rows() -> pd.DataFrame:
    """
    Build a DataFrame of training rows from Signal records that have a
    confirmed outcome (win/loss).  Each row uses the indicator snapshot
    stored in Signal.features at the time of signal generation.

    A WIN label = 1 if the signal was LONG, 0 if it was SHORT.
    A LOSS label = 0 if the signal was LONG, 1 if it was SHORT.
    (i.e. label always means "next bar went up".)
    """
    from strategy.models import Signal

    qs = Signal.objects.filter(
        outcome__isnull=False,
        acted_on=True,
    ).values('direction', 'outcome', 'features')

    rows = []
    for record in qs:
        features = record['features']
        # Only use rows where all feature columns were captured.
        if not all(col in features for col in FEATURE_COLS):
            continue
        is_long = record['direction'] == Signal.LONG
        is_win = record['outcome'] == Signal.WIN
        # Map to 3-class labels: 2=LONG (price up), 0=SHORT (price down).
        # Live trades have binary outcomes only; HOLD (1) is never generated here.
        label = 2 if (is_long == is_win) else 0
        row = {col: features[col] for col in FEATURE_COLS}
        row['label'] = label
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows, columns=FEATURE_COLS + ['label'])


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
            default=500,
            help='LightGBM max boosting rounds — early stopping will reduce this (default: 500)',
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

        self.stdout.write(f'Downloading {years}y of daily bars for: {', '.join(symbols)}')

        # Load SPY as benchmark for spy_relative feature.
        # Falls back gracefully if unavailable.
        spy_returns = None
        try:
            spy_df = yf.download(
                'SPY', start=start, end=end,
                auto_adjust=True, progress=False,
            )
            if spy_df is not None and not spy_df.empty:
                if isinstance(spy_df.columns, pd.MultiIndex):
                    spy_df.columns = spy_df.columns.get_level_values(0)
                spy_df.columns = [c.lower() for c in spy_df.columns]
                spy_returns = spy_df['close'].pct_change(1, fill_method=None)
                spy_returns.index = spy_returns.index.tz_localize(None)
                self.stdout.write('  SPY benchmark loaded for spy_relative feature')
        except Exception as exc:
            self.stdout.write(
                self.style.WARNING(f'  SPY download failed ({exc}); spy_relative=0')
            )

        frames = []
        for ticker in symbols:
            self.stdout.write(f'  {ticker}...', ending=' ')
            df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if df is None or df.empty:
                self.stdout.write(self.style.WARNING('no data'))
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.columns = [c.lower() for c in df.columns]

            # Normalise index timezone before passing to add_indicators so
            # the spy_returns reindex aligns correctly.
            if hasattr(df.index, 'tz') and df.index.tz is not None:
                df.index = df.index.tz_localize(None)

            # Compute indicators per-symbol so rolling windows never cross
            # symbol boundaries when we later concatenate.
            df = add_indicators(df, spy_returns=spy_returns)
            # Three-class label: 2=LONG, 1=HOLD (dead-zone), 0=SHORT
            future_return = df['close'].shift(-1) / df['close'] - 1
            df['label'] = 1  # HOLD by default
            df.loc[future_return > LABEL_THRESHOLD, 'label'] = 2
            df.loc[future_return < -LABEL_THRESHOLD, 'label'] = 0
            df = df.dropna(subset=FEATURE_COLS + ['label'])
            if len(df) < MIN_BARS:
                self.stdout.write(self.style.WARNING(f'only {len(df)} usable bars, skipping'))
                continue
            frames.append(df[FEATURE_COLS + ['label']])
            self.stdout.write(self.style.SUCCESS(f'{len(df)} usable bars'))

        if not frames:
            self.stderr.write('No data downloaded. Aborting.')
            return

        combined = pd.concat(frames)

        # Append live-traded feedback rows (signals with confirmed win/loss outcomes).
        feedback_df = _load_feedback_rows()
        if not feedback_df.empty:
            combined = pd.concat([combined, feedback_df], ignore_index=True)
            self.stdout.write(
                self.style.SUCCESS(
                    f'Appended {len(feedback_df)} feedback rows from live trades.'
                )
            )

        self.stdout.write(f'Training on {len(combined):,} total samples across {len(frames)} symbols...')

        model = train(combined, num_boost_round=rounds, raw=False)

        importance = dict(zip(model.feature_name(), model.feature_importance()))
        top = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]

        self.stdout.write(self.style.SUCCESS('Model trained and saved.'))
        self.stdout.write('Top 5 features by importance:')
        for feat, score in top:
            self.stdout.write(f'  {feat}: {score}')
