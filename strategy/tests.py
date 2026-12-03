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

    def test_train_fn_skips_all_nan_window(self):
        """
        Regression: PyBroker pads symbols with NaN before they list (ARM
        pre-2023). An all-NaN window made pandas-ta's atr crash on isnan(None).
        """
        from strategy.management.commands.run_backtest import _train_fn

        bars = make_bars(300)
        nan = pd.Series(np.nan, index=range(len(bars)))
        train = SimpleNamespace(date=pd.Series(bars.index), **{c: nan for c in bars.columns})
        self.assertIsNone(_train_fn('ARM', train, None))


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


# ---------------------------------------------------------------------------
# SMA crossover
# ---------------------------------------------------------------------------

from io import StringIO  # noqa: E402

from django.core.management import CommandError, call_command  # noqa: E402

from market.models import Bar, Symbol  # noqa: E402
from strategy.models import BacktestRun  # noqa: E402
from strategy.sma import DEATH_CROSS, GOLDEN_CROSS, sma_crossover  # noqa: E402


def v_shape(n_down=40, n_up=40, n_down2=40):
    """Prices fall, rise, fall: one golden cross then one death cross."""
    prices = np.concatenate([
        np.linspace(100, 60, n_down),
        np.linspace(60, 140, n_up),
        np.linspace(140, 70, n_down2),
    ])
    return pd.Series(prices, index=pd.bdate_range('2023-01-02', periods=len(prices)))


class SmaCrossoverTests(SimpleTestCase):
    def test_one_golden_then_one_death_cross(self):
        out = sma_crossover(v_shape(), fast=5, slow=20)
        golden = out.index[out['cross'] == GOLDEN_CROSS]
        death = out.index[out['cross'] == DEATH_CROSS]
        self.assertEqual(len(golden), 1)
        self.assertEqual(len(death), 1)
        self.assertLess(golden[0], death[0])

    def test_cross_bar_matches_sma_flip(self):
        out = sma_crossover(v_shape(), fast=5, slow=20)
        i = out.index.get_loc(out.index[out['cross'] == GOLDEN_CROSS][0])
        self.assertGreater(out['sma_fast'].iloc[i], out['sma_slow'].iloc[i])
        self.assertLessEqual(out['sma_fast'].iloc[i - 1], out['sma_slow'].iloc[i - 1])

    def test_sma_values_match_rolling_mean(self):
        close = v_shape()
        out = sma_crossover(close, fast=5, slow=20)
        pd.testing.assert_series_equal(
            out['sma_slow'], close.rolling(20).mean(), check_names=False,
        )

    def test_no_cross_during_warmup_or_on_short_series(self):
        out = sma_crossover(v_shape(), fast=5, slow=20)
        self.assertTrue((out['cross'].iloc[:20] == 0).all())
        short = sma_crossover(v_shape().iloc[:15], fast=5, slow=20)
        self.assertTrue((short['cross'] == 0).all())

    def test_signal_uses_only_past_data(self):
        close = v_shape()
        full = sma_crossover(close, fast=5, slow=20)['cross']
        for cut in (50, 70, 100):
            partial = sma_crossover(close.iloc[:cut], fast=5, slow=20)['cross']
            pd.testing.assert_series_equal(partial, full.iloc[:cut])

    def test_rejects_fast_not_shorter_than_slow(self):
        with self.assertRaises(ValueError):
            sma_crossover(v_shape(), fast=20, slow=20)


class SmaBacktestCommandTests(TestCase):
    def _store(self, ticker, close):
        sym = Symbol.objects.create(ticker=ticker)
        Bar.objects.bulk_create([
            Bar(symbol=sym, timestamp=pd.Timestamp(ts, tz='UTC'), open=c, high=c * 1.01,
                low=c * 0.99, close=c, volume=1_000_000, timeframe=Bar.TIMEFRAME_1D)
            for ts, c in close.items()
        ])

    def test_backtest_trades_crossovers_from_stored_bars(self):
        self._store('AAA', v_shape())
        out = StringIO()
        call_command('run_sma_backtest', symbols=['AAA'], fast=5, slow=20,
                     cost_pct=0, stdout=out)
        run = BacktestRun.objects.get()
        self.assertEqual(run.model_version, 'sma_5_20')
        self.assertEqual(run.symbols, ['AAA'])
        # One buy on the golden cross, one sell on the death cross.
        self.assertEqual(run.total_trades, 2)
        # Bought in the uptrend, sold before the full drop: made money.
        self.assertGreater(run.total_return_pct, 0)
        self.assertIn('SMA crossover results', out.getvalue())

    def test_no_stored_bars_errors(self):
        with self.assertRaises(CommandError):
            call_command('run_sma_backtest', symbols=['NOPE'], stdout=StringIO())


class EvaluationTests(SimpleTestCase):
    """Judge code for strategy.evaluation: splits, labels, metrics, sim."""

    def _panel(self, n=400):
        from strategy import evaluation as ev
        bars = {s: make_bars(n, seed=i) for i, s in enumerate(['AAA', 'BBB', 'CCC'])}
        return ev.build_panel(bars, make_bars(n, seed=99))

    def test_constants_match_live_agent(self):
        from strategy import agent
        from strategy import evaluation as ev
        self.assertEqual(ev.V1_LABEL_THRESHOLD, agent.LABEL_THRESHOLD)
        self.assertEqual(ev.V1_SIGNAL_THRESHOLD, agent.SIGNAL_THRESHOLD)
        self.assertEqual(ev.V1_PARAMS, agent.LGB_PARAMS)

    def test_purged_folds_never_overlap_and_respect_embargo(self):
        from strategy import evaluation as ev
        dates = pd.bdate_range('2020-01-01', periods=500)
        folds = ev.purged_walk_forward(dates, n_folds=5, embargo=5)
        self.assertEqual(len(folds), 5)
        uniq = np.array(sorted(dates))
        for tr, te in folds:
            self.assertLess(tr.max(), te.min())
            gap = np.searchsorted(uniq, te.min()) - np.searchsorted(uniq, tr.max()) - 1
            self.assertGreaterEqual(gap, 5)

    def test_v2_features_are_price_scale_free(self):
        from strategy import evaluation as ev
        bars = make_bars(200)
        scaled = bars.copy()
        scaled[['open', 'high', 'low', 'close']] *= 37.0
        spy = make_bars(200, seed=5)
        a = ev.build_panel({'X': bars}, spy).dropna(subset=ev.V2_FEATURES)
        b = ev.build_panel({'X': scaled}, spy).dropna(subset=ev.V2_FEATURES)
        pd.testing.assert_frame_equal(
            a[ev.V2_FEATURES].reset_index(drop=True),
            b[ev.V2_FEATURES].reset_index(drop=True), rtol=1e-6)

    def test_row_order_split_validates_on_last_symbols(self):
        from strategy import evaluation as ev
        rep = ev.row_order_split_report(self._panel())
        self.assertEqual(rep['val_symbols'], ['CCC'])
        self.assertGreater(rep['train_date_max'], rep['val_date_min'])

    def test_vol_labels(self):
        from strategy import evaluation as ev
        nr = pd.Series([0.02, -0.02, 0.001, np.nan])
        vol = pd.Series([0.01, 0.01, 0.01, 0.01])
        lab = ev.make_labels_vol(nr, vol, k=0.5)
        self.assertEqual(lab.iloc[:3].tolist(), [2, 0, 1])
        self.assertTrue(np.isnan(lab.iloc[3]))

    def test_auc_and_logloss(self):
        from strategy import evaluation as ev
        self.assertAlmostEqual(ev.auc(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9])), 1.0)
        self.assertAlmostEqual(ev.auc(np.array([0, 1, 0, 1]), np.array([.5, .5, .5, .5])), 0.5)
        p = np.full((4, 3), 1 / 3)
        self.assertAlmostEqual(ev.multi_logloss(np.array([0, 1, 2, 1]), p), np.log(3))

    def test_simulation_charges_costs_and_books_next_day(self):
        from strategy import evaluation as ev
        dates = pd.bdate_range('2024-01-01', periods=3)
        preds = pd.DataFrame({'date': dates, 'symbol': 'X', 'signal': [1, 1, -1],
                              'next_return': [0.10, 0.0, 0.0]})
        eq = ev.simulate_long_only(preds, cash=100.0, max_position_pct=100, cost_pct=1.0)
        self.assertEqual(eq.iloc[0], 100.0)
        # Day 1: +10% on full book, minus 1% entry cost.
        self.assertAlmostEqual(eq.iloc[1], 100 * (1 + 0.10 - 0.01))

    def test_evaluate_variant_runs_end_to_end(self):
        from strategy import evaluation as ev
        panel = self._panel(600)
        for name in ev.VARIANTS:
            res = ev.evaluate_variant(panel, name, n_folds=3)
            self.assertEqual(len(res['folds']), 3)
            self.assertFalse(res['predictions'].empty)

    def test_v3_rank_ic_and_alpha(self):
        from strategy import evaluation as ev
        dates = pd.bdate_range('2024-01-01', periods=40)
        rows = [{'date': d, 'symbol': s, 'score': i, 'fwd_excess': i * 0.01}
                for d in dates for i, s in enumerate('ABCDE')]
        ic = ev.daily_rank_ic(pd.DataFrame(rows))
        self.assertAlmostEqual(ic['ic_mean'], 1.0)
        idx = pd.bdate_range('2024-01-01', periods=300)
        rng = np.random.default_rng(1)
        spy = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 300)), index=idx)
        strat = pd.Series(100 * np.cumprod(1 + spy.pct_change().fillna(0) + 0.001), index=idx)
        a = ev.alpha_regression(strat, pd.DataFrame({'SPY': spy}))
        self.assertAlmostEqual(a['beta_SPY'], 1.0, places=2)
        self.assertGreater(a['alpha_ann_pct'], 20)

    def test_v3_labels_are_quintiles(self):
        from strategy import evaluation as ev
        panel = self._panel(400)
        lab = panel['label_xs'].dropna()
        self.assertTrue(set(lab.unique()) <= {0, 1, 2, 3, 4})
        self.assertTrue(set(ev.V3_FEATURES) <= set(panel.columns))
