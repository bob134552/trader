from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pandas as pd
from django.test import SimpleTestCase, TestCase

from orders.models import Order, PortfolioSnapshot, Position
from strategy.agent import LABEL_THRESHOLD, _build_labels
from strategy.benchmark import buy_and_hold_equity, perf_stats
from strategy.indicators import FEATURE_COLS, add_indicators
from strategy.models import Signal, StrategyConfig
from strategy.risk import RiskEngine


def make_bars(n=300, seed=0, start='2022-01-03'):
    """Synthetic daily OHLCV random walk with a business-day DatetimeIndex."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({
        'open': open_,
        'high': np.maximum(open_, close) * 1.01,
        'low': np.minimum(open_, close) * 0.99,
        'close': close,
        'volume': rng.integers(1_000_000, 5_000_000, n).astype(float),
    }, index=idx)


class BenchmarkTests(SimpleTestCase):
    def test_doubling_over_one_year(self):
        equity = pd.Series(np.linspace(100, 200, 253))
        st = perf_stats(equity)
        self.assertAlmostEqual(st['total_return_pct'], 100.0)
        self.assertAlmostEqual(st['cagr_pct'], 100.0)
        self.assertEqual(st['max_drawdown_pct'], 0.0)
        self.assertGreater(st['sharpe'], 0)

    def test_max_drawdown_is_peak_to_trough(self):
        st = perf_stats(pd.Series([100, 120, 90, 110]))
        self.assertAlmostEqual(st['max_drawdown_pct'], -25.0)

    def test_flat_curve_has_zero_sharpe(self):
        self.assertEqual(perf_stats(pd.Series([100.0] * 10))['sharpe'], 0.0)

    def test_degenerate_input(self):
        self.assertEqual(perf_stats(pd.Series([100.0]))['total_return_pct'], 0.0)

    def test_buy_and_hold_equal_weight(self):
        prices = pd.DataFrame({'A': [10.0, 20.0], 'B': [50.0, 50.0]})
        equity = buy_and_hold_equity(prices, 1000)
        # 500 in A doubles, 500 in B flat.
        self.assertEqual(equity.tolist(), [1000.0, 1500.0])


class IndicatorTests(SimpleTestCase):
    def test_features_do_not_use_future_bars(self):
        """Each row's features must be identical whether or not later bars exist."""
        bars = make_bars(200)
        full = add_indicators(bars)[FEATURE_COLS]
        for cut in (80, 120, 199):
            partial = add_indicators(bars.iloc[:cut])[FEATURE_COLS]
            pd.testing.assert_series_equal(
                partial.iloc[-1], full.iloc[cut - 1], check_names=False,
                obj=f'features at bar {cut - 1}',
            )

    def test_all_features_present_and_finite_after_warmup(self):
        df = add_indicators(make_bars(100))
        self.assertTrue(set(FEATURE_COLS) <= set(df.columns))
        self.assertFalse(df[FEATURE_COLS].iloc[-1].isna().any())

    def test_labels_use_next_day_return(self):
        up = 1 + 2 * LABEL_THRESHOLD
        df = pd.DataFrame({'close': [100.0, 100 * up, 100.0, 100.0]})
        # bar0 -> bar1 rises: LONG; bar1 -> bar2 falls: SHORT; flat: HOLD;
        # last bar has no next day: HOLD.
        self.assertEqual(_build_labels(df).tolist(), [2, 0, 1, 1])


class BacktestTrainFnTests(SimpleTestCase):
    def test_train_fn_handles_pybroker_integer_indexed_series(self):
        """
        Regression: PyBroker passes Series with an integer index. Building the
        frame with a date index used to reindex every value to NaN, so
        add_indicators crashed and no model was ever trained.
        """
        from strategy.management.commands.run_backtest import _train_fn

        bars = make_bars(300)
        offset = pd.RangeIndex(7, 7 + len(bars))
        train = SimpleNamespace(
            date=pd.Series(bars.index, index=offset),
            **{c: pd.Series(bars[c].to_numpy(), index=offset) for c in bars.columns},
        )
        model = _train_fn('TEST', train, None)
        self.assertIsNotNone(model)
        probs = model.predict(np.zeros((1, len(FEATURE_COLS)), dtype=np.float32))
        self.assertEqual(probs.shape, (1, 3))


class RiskEngineTests(TestCase):
    def setUp(self):
        self.config = StrategyConfig.objects.create(
            name='test', auto_trade=True, enabled=True, watchlist=[],
            min_confidence=Decimal('60'), max_position_pct=Decimal('10'),
            daily_loss_cap_pct=Decimal('2'), max_open_positions=5,
            max_total_long_pct=Decimal('80'), max_total_short_pct=Decimal('20'),
        )
        self.engine = RiskEngine(self.config)
        self.snapshot = PortfolioSnapshot.objects.create(
            cash=50_000, equity=100_000, buying_power=100_000, daily_pnl=0,
        )

    def signal(self, direction=Signal.LONG, confidence=75.0, symbol='AAPL'):
        return Signal.objects.create(symbol=symbol, direction=direction, confidence=confidence)

    def assertVetoed(self, signal, fragment):
        approved, reason = self.engine.check(signal, self.snapshot)
        self.assertFalse(approved)
        self.assertIn(fragment, reason)

    def test_clean_signal_is_approved(self):
        self.assertEqual(self.engine.check(self.signal(), self.snapshot), (True, ''))

    def test_halted(self):
        self.config.trading_halted = True
        self.assertVetoed(self.signal(), 'halted')

    def test_disabled(self):
        self.config.enabled = False
        self.assertVetoed(self.signal(), 'disabled')

    def test_auto_trade_off(self):
        self.config.auto_trade = False
        self.assertVetoed(self.signal(), 'Auto-trade is off')

    def test_hold(self):
        self.assertVetoed(self.signal(direction=Signal.HOLD), 'HOLD')

    def test_low_confidence(self):
        self.assertVetoed(self.signal(confidence=59.9), 'below minimum')

    def test_watchlist(self):
        self.config.watchlist = ['MSFT']
        self.assertVetoed(self.signal(symbol='AAPL'), 'not in the watchlist')

    def test_daily_loss_cap_halts_trading(self):
        self.snapshot.daily_pnl = Decimal('-2000')  # 2% of 100k
        self.assertVetoed(self.signal(), 'Daily loss cap')
        self.config.refresh_from_db()
        self.assertTrue(self.config.trading_halted)

    def test_loss_below_cap_is_allowed(self):
        self.snapshot.daily_pnl = Decimal('-1999')
        self.assertTrue(self.engine.check(self.signal(), self.snapshot)[0])

    def test_zero_equity(self):
        self.snapshot.equity = 0
        self.assertVetoed(self.signal(), 'zero or negative')

    def test_position_size_cap(self):
        Position.objects.create(symbol='AAPL', qty=50, avg_entry_price=200, current_price=200)
        self.assertVetoed(self.signal(), 'position 10.00% >= max')

    def test_total_long_exposure_cap(self):
        for i in range(4):
            Position.objects.create(symbol=f'S{i}', qty=100, avg_entry_price=200, current_price=200)
        self.assertVetoed(self.signal(), 'Total long exposure 80.0%')

    def test_total_short_exposure_cap(self):
        Position.objects.create(symbol='S0', qty=-100, avg_entry_price=200, current_price=200)
        self.assertVetoed(self.signal(direction=Signal.SHORT), 'Total short exposure 20.0%')

    def test_max_open_positions_counts_pending_orders(self):
        for i in range(5):
            Order.objects.create(symbol=f'S{i}', side=Order.BUY, qty=1)
        self.assertVetoed(self.signal(), 'Max open positions reached: 5/5')
