"""
Management command: run_backtest

Runs a rolling walk-forward backtest using PyBroker's walkforward engine.
Uses our LightGBM model and pandas-ta indicators.

Usage:
    python manage.py run_backtest
    python manage.py run_backtest --symbols AAPL TSLA --start 2021-01-01 --windows 5
"""

import logging

import pandas as pd
import pybroker
from django.core.management.base import BaseCommand
from pybroker import FeeMode, Strategy, YFinance
from pybroker.config import StrategyConfig as PBConfig

from strategy.agent import LABEL_THRESHOLD, SIGNAL_THRESHOLD
from strategy.benchmark import buy_and_hold_equity, equity_curve_points, perf_stats
from strategy.indicators import FEATURE_COLS, MIN_BARS, add_indicators
from strategy.risk import get_active_config

logger = logging.getLogger(__name__)

# Suppress PyBroker's verbose output during backtest.
pybroker.disable_logging()

# Set once in handle(): _signal_fn runs every bar, too often for a DB query.
_max_position_pct = 10.0


def _train_fn(symbol, train_data, test_data):
    """
    PyBroker model training callback.
    Called once per walk-forward window for each symbol.
    Returns a trained LightGBM Booster.
    """
    import numpy as np
    import lightgbm as lgb
    import pandas as pd

    # .to_numpy(): train_data columns are Series with an integer index, so
    # passing them with a date index would reindex every value to NaN.
    df = pd.DataFrame({
        col: np.asarray(getattr(train_data, col), dtype=float)
        for col in ('open', 'high', 'low', 'close', 'volume')
    }, index=pd.DatetimeIndex(np.asarray(train_data.date)))
    # PyBroker pads every symbol to the full date range with NaN (e.g. ARM
    # before its 2023 IPO); drop those rows or the indicators are all NaN.
    df = df.dropna()
    if len(df) < MIN_BARS:
        return None

    df = add_indicators(df)
    future_return = df['close'].shift(-1) / df['close'] - 1
    df['label'] = 1  # HOLD by default
    df.loc[future_return > LABEL_THRESHOLD, 'label'] = 2   # LONG
    df.loc[future_return < -LABEL_THRESHOLD, 'label'] = 0  # SHORT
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

    # DatetimeIndex is required: add_indicators derives day_of_week from it.
    df = pd.DataFrame({
        col: np.asarray(getattr(ctx, col)[-n:], dtype=float)
        for col in ('open', 'high', 'low', 'close', 'volume')
    }, index=pd.DatetimeIndex(np.asarray(ctx.date[-n:])))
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

    if p_long >= SIGNAL_THRESHOLD and not ctx.long_pos():
        price = float(ctx.close[-1])
        if price > 0:
            max_value = float(ctx.total_equity) * _max_position_pct / 100
            ctx.buy_shares = max(1, int(max_value / price))
    elif p_short >= SIGNAL_THRESHOLD and ctx.long_pos():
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
        # Charged as a fee rather than via PyBroker's RandomSlippageModel, which
        # shrinks share counts and cut trading from 127 orders to 4 in testing.
        parser.add_argument(
            '--cost-pct', type=float, default=0.10,
            help='Commission + slippage per fill, %% of order value (0 disables)',
        )

    def handle(self, *args, **options):
        from datetime import date

        global _max_position_pct
        config = get_active_config()
        _max_position_pct = float(config.max_position_pct)

        symbols = options['symbols']
        if not symbols:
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

        cost_pct = options['cost_pct']
        pb_config = PBConfig(
            initial_cash=cash,
            fee_mode=FeeMode.ORDER_PERCENT if cost_pct > 0 else None,
            fee_amount=cost_pct,
            bars_per_year=252,
        )
        strategy = Strategy(YFinance(), start_date=start, end_date=end, config=pb_config)
        strategy.add_execution(_signal_fn, symbols, models=[lgbm_model])

        result = strategy.walkforward(windows=windows, train_size=0.7)

        metrics = _metrics_dict(result.metrics_df)
        equity = result.portfolio['equity'].astype(float)
        final_equity = float(equity.iloc[-1])
        total_return = (final_equity - cash) / cash * 100

        comparison = {'strategy': perf_stats(equity)}
        # PyBroker's trade_count/win_rate disagree with its own order log
        # (10 trades vs 2,160 orders in testing), so report fills and exposure directly.
        cash_series = result.portfolio['cash'].astype(float)
        activity = {
            'fills': int(len(result.orders)),
            'avg_invested_pct': float((1 - cash_series / equity).mean() * 100),
        }
        comparison.update(self._benchmarks(symbols, equity.index, cash))
        self._print_comparison(comparison, activity, cost_pct)

        self._save_backtest_run(
            symbols=symbols,
            start=start,
            end=end,
            windows=windows,
            cash=cash,
            final_equity=final_equity,
            total_return=total_return,
            metrics=metrics,
            activity=activity,
            comparison=comparison,
            costs={'cost_pct_per_fill': cost_pct},
            equity_curve=equity_curve_points(equity),
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _benchmarks(symbols, dates, cash) -> dict:
        """
        Buy-and-hold over exactly the out-of-sample dates the strategy traded:
        SPY, and the same symbols equal-weighted. Uses dividend-adjusted closes,
        so the benchmarks get dividends the strategy does not: a strict bar.
        """
        start = dates[0].strftime('%Y-%m-%d')
        # +1 day: the datasource end date is exclusive in practice.
        end = (dates[-1] + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        bars = YFinance().query(sorted(set(symbols) | {'SPY'}), start, end)
        prices = bars.pivot(index='date', columns='symbol', values='adj_close').astype(float)
        prices = prices.reindex(dates).ffill()
        return {
            'spy_buy_hold': perf_stats(buy_and_hold_equity(prices[['SPY']], cash)),
            'symbols_buy_hold': perf_stats(
                buy_and_hold_equity(prices[[s for s in symbols if s in prices]], cash)
            ),
        }

    def _print_comparison(self, comparison, activity, cost_pct):
        self.stdout.write(self.style.SUCCESS('\n=== Out-of-sample results ==='))
        self.stdout.write(
            f'Costs: {cost_pct:.2f}% of order value per fill. '
            f'Fills: {activity["fills"]}, '
            f'avg invested: {activity["avg_invested_pct"]:.1f}%'
        )
        header = f'{"":<18}{"Return %":>10}{"CAGR %":>9}{"Sharpe":>8}{"Max DD %":>10}'
        self.stdout.write(header)
        for name, st in comparison.items():
            self.stdout.write(
                f'{name:<18}{st["total_return_pct"]:>10.2f}{st["cagr_pct"]:>9.2f}'
                f'{st["sharpe"]:>8.2f}{st["max_drawdown_pct"]:>10.2f}'
            )
        alpha = comparison['strategy']['cagr_pct'] - comparison['spy_buy_hold']['cagr_pct']
        style = self.style.SUCCESS if alpha > 0 else self.style.WARNING
        self.stdout.write(style(f'CAGR vs SPY: {alpha:+.2f} pts/yr'))

    def _save_backtest_run(
        self, symbols, start, end, windows, cash, final_equity,
        total_return, metrics, activity, comparison, costs, equity_curve=None,
    ):
        from strategy.agent import _get_latest_model_path
        from strategy.models import BacktestRun

        model_version = ''
        try:
            mp = _get_latest_model_path()
            if mp:
                model_version = mp.name
        except Exception:
            pass

        strat = comparison['strategy']
        run = BacktestRun.objects.create(
            symbols=symbols,
            start_date=start,
            end_date=end,
            windows=windows,
            initial_cash=cash,
            final_equity=round(final_equity, 2),
            total_return_pct=round(total_return, 4),
            sharpe_ratio=round(strat['sharpe'], 4),
            max_drawdown_pct=round(strat['max_drawdown_pct'], 4),
            win_rate_pct=None,
            total_trades=activity['fills'],
            metrics_json={
                'pybroker': metrics, 'activity': activity,
                'comparison': comparison, 'costs': costs,
                'equity_curve': equity_curve or [],
            },
            model_version=model_version,
        )
        self.stdout.write(
            self.style.SUCCESS(f'BacktestRun saved: {run.run_id}')
        )


def _metrics_dict(metrics_df) -> dict:
    """PyBroker's metrics_df is long-form (name, value) rows: make it JSON-safe."""
    out = {}
    for name, value in zip(metrics_df['name'], metrics_df['value']):
        try:
            out[name] = float(value)
        except (TypeError, ValueError):
            out[name] = str(value)  # e.g. max_drawdown_date Timestamp
    return out
