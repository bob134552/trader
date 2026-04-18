"""
Management command: run_backtest

Runs a rolling walk-forward backtest using PyBroker's walkforward engine.
Uses our LightGBM model and pandas-ta indicators.

Usage:
    python manage.py run_backtest
    python manage.py run_backtest --symbols AAPL TSLA --start 2021-01-01 --windows 5
"""

import logging

import pybroker
from django.core.management.base import BaseCommand
from pybroker import Strategy, YFinance
from pybroker.config import StrategyConfig as PBConfig

from strategy.indicators import FEATURE_COLS, add_indicators
from strategy.risk import get_active_config

logger = logging.getLogger(__name__)

# Suppress PyBroker's verbose output during backtest.
pybroker.disable_logging()


def _train_fn(symbol, train_data, test_data):
    """
    PyBroker model training callback.
    Called once per walk-forward window for each symbol.
    Returns a trained LightGBM Booster.
    """
    import numpy as np
    import lightgbm as lgb
    import pandas as pd

    df = pd.DataFrame({
        'open': train_data.open,
        'high': train_data.high,
        'low': train_data.low,
        'close': train_data.close,
        'volume': train_data.volume,
    }, index=train_data.date)

    df = add_indicators(df)
    future_return = df['close'].shift(-1) / df['close'] - 1
    df['label'] = 1  # HOLD by default
    df.loc[future_return > 0.005, 'label'] = 2   # LONG
    df.loc[future_return < -0.005, 'label'] = 0  # SHORT
    df = df.dropna(subset=FEATURE_COLS + ['label'])

    if len(df) < 50:
        return None

    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df['label'].values

    dataset = lgb.Dataset(X, label=y, feature_name=FEATURE_COLS)
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'metric': 'multi_logloss',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'is_unbalance': True,
        'verbose': -1,
    }
    return lgb.train(params, dataset, num_boost_round=200)


def _signal_fn(ctx):
    """
    PyBroker strategy execution callback.
    Called for each bar in the test window.
    """
    import numpy as np
    import pandas as pd

    model = ctx.model('lgbm')
    if model is None:
        return

    # Build feature row from the last MIN_BARS bars of context data.
    n = 60
    if len(ctx.close) < n:
        return

    df = pd.DataFrame({
        'open': ctx.open[-n:],
        'high': ctx.high[-n:],
        'low': ctx.low[-n:],
        'close': ctx.close[-n:],
        'volume': ctx.volume[-n:],
    })
    df = add_indicators(df)

    latest = df[FEATURE_COLS].iloc[-1]
    if latest.isna().any():
        return

    X = latest.to_numpy(dtype=np.float32).reshape(1, -1)
    # model.predict returns shape (1, 3): [P(SHORT), P(HOLD), P(LONG)]
    probs = model.predict(X)[0]
    if not hasattr(probs, '__len__') or len(probs) != 3:
        return
    p_short, p_long = float(probs[0]), float(probs[2])

    if p_long >= 0.45 and not ctx.long_pos():
        ctx.buy_shares = 10
    elif p_short >= 0.45 and ctx.long_pos():
        ctx.sell_shares = ctx.long_pos().shares


class Command(BaseCommand):
    help = 'Run a walk-forward backtest with the LightGBM strategy via PyBroker.'

    def add_arguments(self, parser):
        parser.add_argument(
            '--symbols',
            nargs='+',
            help='Symbols to backtest (default: watchlist in StrategyConfig)',
        )
        parser.add_argument('--start', default='2020-01-01', help='Backtest start date')
        parser.add_argument('--end', default=None, help='Backtest end date (default: today)')
        parser.add_argument('--windows', type=int, default=5, help='Walk-forward windows')
        parser.add_argument('--cash', type=float, default=100_000.0, help='Starting cash')

    def handle(self, *args, **options):
        from datetime import date

        symbols = options['symbols']
        if not symbols:
            config = get_active_config()
            symbols = config.watchlist

        if not symbols:
            self.stderr.write('No symbols specified and watchlist is empty. Aborting.')
            return

        start = options['start']
        end = options['end'] or date.today().strftime('%Y-%m-%d')
        windows = options['windows']
        cash = options['cash']

        self.stdout.write(
            f'Running {windows}-window walk-forward backtest on {", ".join(symbols)} '
            f'from {start} to {end} with ${cash:,.0f} starting capital...'
        )

        lgbm_model = pybroker.model('lgbm', _train_fn)

        pb_config = PBConfig(initial_cash=cash)
        strategy = Strategy(YFinance(), start_date=start, end_date=end, config=pb_config)
        strategy.add_execution(_signal_fn, symbols, models=[lgbm_model])

        result = strategy.walkforward(windows=windows, train_size=0.7)

        self.stdout.write(self.style.SUCCESS('\n=== Backtest Results ==='))
        self.stdout.write(str(result.metrics_df))

        if hasattr(result, 'portfolio'):
            final_value = result.portfolio['equity'].iloc[-1]
            total_return = (final_value - cash) / cash * 100
            self.stdout.write(f'\nTotal return: {total_return:.2f}%')
