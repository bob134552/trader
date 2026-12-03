"""
Management command: run_sma_backtest

Backtests the SMA crossover strategy (strategy/sma.py) with PyBroker on the
daily bars already stored in market.Bar. No network calls: sync bars first.

Signals are taken on a bar's close and filled on the next bar (PyBroker's
default buy/sell delay of 1), so the test never trades on information it
could not have had.

Usage:
    python manage.py run_sma_backtest --symbols AAPL MSFT
    python manage.py run_sma_backtest --symbols SPY --fast 50 --slow 200 --start 2018-01-01
"""

import pandas as pd
import pybroker
from django.core.management.base import BaseCommand, CommandError
from pybroker import FeeMode, Strategy
from pybroker.config import StrategyConfig as PBConfig

from market.models import Bar
from strategy.benchmark import buy_and_hold_equity, equity_curve_points, perf_stats
from strategy.sma import DEATH_CROSS, DEFAULT_FAST, DEFAULT_SLOW, GOLDEN_CROSS, add_crossover_columns

pybroker.disable_logging()
pybroker.register_columns('sma_fast', 'sma_slow', 'cross')


def load_stored_bars(symbols, start=None, end=None) -> pd.DataFrame:
    """Daily bars from market.Bar as a long-form PyBroker frame."""
    qs = Bar.objects.filter(
        symbol__ticker__in=symbols, timeframe=Bar.TIMEFRAME_1D,
    ).order_by('symbol__ticker', 'timestamp')
    if start:
        qs = qs.filter(timestamp__date__gte=start)
    if end:
        qs = qs.filter(timestamp__date__lte=end)

    rows = list(qs.values_list(
        'symbol__ticker', 'timestamp', 'open', 'high', 'low', 'close', 'volume',
    ))
    df = pd.DataFrame(rows, columns=['symbol', 'date', 'open', 'high', 'low', 'close', 'volume'])
    if df.empty:
        return df
    # PyBroker wants naive dates; daily bars are keyed on the trading day.
    df['date'] = pd.to_datetime(df['date'], utc=True).dt.tz_convert(None).dt.normalize()
    df[['open', 'high', 'low', 'close']] = df[['open', 'high', 'low', 'close']].astype(float)
    df['volume'] = df['volume'].astype(float)
    return df


def make_exec_fn(n_symbols: int):
    """Each symbol gets an equal slice of equity when it enters."""
    weight = 1.0 / n_symbols

    def exec_fn(ctx):
        cross = ctx.cross[-1]
        if cross == GOLDEN_CROSS and not ctx.long_pos():
            shares = ctx.calc_target_shares(weight)
            if shares > 0:
                ctx.buy_shares = shares
        elif cross == DEATH_CROSS and ctx.long_pos():
            ctx.sell_all_shares()

    return exec_fn


class Command(BaseCommand):
    help = 'Backtest the SMA crossover strategy on stored daily bars via PyBroker.'

    def add_arguments(self, parser):
        parser.add_argument('--symbols', nargs='+', required=True, help='Tickers to backtest')
        parser.add_argument('--fast', type=int, default=DEFAULT_FAST, help='Fast SMA length')
        parser.add_argument('--slow', type=int, default=DEFAULT_SLOW, help='Slow SMA length')
        parser.add_argument('--start', default=None, help='First bar date (default: earliest stored)')
        parser.add_argument('--end', default=None, help='Last bar date (default: latest stored)')
        parser.add_argument('--cash', type=float, default=100_000.0, help='Starting cash')
        parser.add_argument(
            '--cost-pct', type=float, default=0.10,
            help='Commission + slippage per fill, %% of order value (0 disables)',
        )
        parser.add_argument('--no-save', action='store_true', help='Do not save a BacktestRun row')

    def handle(self, *args, **options):
        symbols = sorted({s.upper() for s in options['symbols']})
        fast, slow = options['fast'], options['slow']
        cash, cost_pct = options['cash'], options['cost_pct']
        if fast >= slow:
            raise CommandError(f'--fast ({fast}) must be shorter than --slow ({slow})')

        bars = load_stored_bars(symbols, options['start'], options['end'])
        if bars.empty:
            raise CommandError(
                f'No stored daily bars for {", ".join(symbols)}. Sync bars into market.Bar first.'
            )
        counts = bars.groupby('symbol').size()
        missing = [s for s in symbols if s not in counts.index]
        if missing:
            self.stderr.write(self.style.WARNING(f'No stored bars for: {", ".join(missing)}'))
        short = [s for s, n in counts.items() if n <= slow]
        if short:
            self.stderr.write(self.style.WARNING(
                f'Fewer than {slow + 1} bars, so no crossover possible: {", ".join(short)}'
            ))
        traded = list(counts.index)

        bars = add_crossover_columns(bars, fast, slow)
        start = bars['date'].min()
        end = bars['date'].max()
        self.stdout.write(
            f'SMA {fast}/{slow} crossover on {", ".join(traded)} '
            f'from {start:%Y-%m-%d} to {end:%Y-%m-%d} ({len(bars)} bars), '
            f'${cash:,.0f} starting cash...'
        )

        pb_config = PBConfig(
            initial_cash=cash,
            fee_mode=FeeMode.ORDER_PERCENT if cost_pct > 0 else None,
            fee_amount=cost_pct,
            bars_per_year=252,
        )
        strategy = Strategy(bars, start_date=start, end_date=end, config=pb_config)
        strategy.add_execution(make_exec_fn(len(traded)), traded)
        result = strategy.backtest(disable_parallel=True)

        equity = result.portfolio['equity'].astype(float)
        final_equity = float(equity.iloc[-1])
        prices = bars.pivot(index='date', columns='symbol', values='close').reindex(equity.index).ffill()
        comparison = {
            'strategy': perf_stats(equity),
            'symbols_buy_hold': perf_stats(buy_and_hold_equity(prices, cash)),
        }
        activity = {
            'fills': int(len(result.orders)),
            'avg_invested_pct': float(
                (1 - result.portfolio['cash'].astype(float) / equity).mean() * 100
            ),
        }
        self._print(comparison, activity, cost_pct)

        if not options['no_save']:
            activity['equity_curve'] = equity_curve_points(equity)
            self._save(traded, start, end, cash, final_equity, comparison, activity,
                       result.metrics_df, fast, slow, cost_pct)

    def _print(self, comparison, activity, cost_pct):
        self.stdout.write(self.style.SUCCESS('\n=== SMA crossover results ==='))
        self.stdout.write(
            f'Costs: {cost_pct:.2f}% per fill. Fills: {activity["fills"]}, '
            f'avg invested: {activity["avg_invested_pct"]:.1f}%'
        )
        self.stdout.write(f'{"":<18}{"Return %":>10}{"CAGR %":>9}{"Sharpe":>8}{"Max DD %":>10}')
        for name, st in comparison.items():
            self.stdout.write(
                f'{name:<18}{st["total_return_pct"]:>10.2f}{st["cagr_pct"]:>9.2f}'
                f'{st["sharpe"]:>8.2f}{st["max_drawdown_pct"]:>10.2f}'
            )

    def _save(self, symbols, start, end, cash, final_equity, comparison, activity,
              metrics_df, fast, slow, cost_pct):
        from strategy.management.commands.run_backtest import _metrics_dict
        from strategy.models import BacktestRun

        strat = comparison['strategy']
        run = BacktestRun.objects.create(
            symbols=symbols,
            start_date=start.date(),
            end_date=end.date(),
            windows=1,
            initial_cash=cash,
            final_equity=round(final_equity, 2),
            total_return_pct=round(strat['total_return_pct'], 4),
            sharpe_ratio=round(strat['sharpe'], 4),
            max_drawdown_pct=round(strat['max_drawdown_pct'], 4),
            win_rate_pct=None,
            total_trades=activity['fills'],
            metrics_json={
                'strategy': 'sma_crossover',
                'params': {'fast': fast, 'slow': slow},
                'pybroker': _metrics_dict(metrics_df),
                'activity': {k: v for k, v in activity.items() if k != 'equity_curve'},
                'comparison': comparison,
                'costs': {'cost_pct_per_fill': cost_pct},
                'equity_curve': activity.get('equity_curve', []),
                'data_source': 'market.Bar (1D)',
            },
            model_version=f'sma_{fast}_{slow}',
        )
        self.stdout.write(self.style.SUCCESS(f'BacktestRun saved: {run.run_id}'))
