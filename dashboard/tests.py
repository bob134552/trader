from decimal import Decimal

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from orders.models import Order, PortfolioSnapshot, Position
from strategy.models import Signal
from strategy.risk import get_active_config

from .views import _performance_stats, _pnl_by_symbol, _positions_context


class LoggedInTestCase(TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        from unittest import mock

        from . import model_health

        # Keep page tests independent of any real reports/ on this machine.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(model_health, '_reports_dir', return_value=Path(tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

        user = get_user_model().objects.create_user('bob', password='pw')
        self.client.force_login(user)


class PositionReturnTests(TestCase):
    def test_return_is_percent_of_cost_basis(self):
        # 10 shares bought at $100, now $105: +$50 is +5%, not 50%.
        Position.objects.create(
            symbol='AAPL', qty=Decimal('10'), avg_entry_price=Decimal('100'),
            current_price=Decimal('105'), unrealized_pnl=Decimal('50'),
        )
        ctx = _positions_context()
        self.assertAlmostEqual(float(ctx['positions'][0].pnl_pct), 5.0)
        self.assertEqual(ctx['total_pnl'], Decimal('50'))
        self.assertTrue(ctx['has_profitable'])

    def test_short_position_uses_absolute_cost_basis(self):
        Position.objects.create(
            symbol='TSLA', qty=Decimal('-4'), avg_entry_price=Decimal('250'),
            current_price=Decimal('240'), unrealized_pnl=Decimal('40'),
        )
        ctx = _positions_context()
        self.assertAlmostEqual(float(ctx['positions'][0].pnl_pct), 4.0)


class RealisedPnlTests(TestCase):
    def _trade(self, symbol, direction, entry, exit_, qty, outcome):
        sig = Signal.objects.create(
            symbol=symbol, direction=direction, confidence=60, acted_on=True,
            outcome=outcome, entry_price=Decimal(entry), exit_price=Decimal(exit_),
        )
        if qty is not None:
            side = Order.BUY if direction == Signal.LONG else Order.SELL
            Order.objects.create(
                signal=sig, symbol=symbol, side=side, qty=Decimal(qty),
                filled_price=Decimal(entry), status=Order.FILLED,
            )
        return sig

    def test_pnl_is_multiplied_by_filled_quantity(self):
        self._trade('AAPL', Signal.LONG, '100', '110', '10', Signal.WIN)   # +100
        self._trade('MSFT', Signal.SHORT, '50', '55', '4', Signal.LOSS)    # -20
        stats = _performance_stats()
        self.assertEqual(stats['wins'], 1)
        self.assertEqual(stats['losses'], 1)
        self.assertEqual(stats['avg_win'], 100.0)
        self.assertEqual(stats['avg_loss'], 20.0)
        self.assertEqual(stats['profit_factor'], 5.0)
        self.assertEqual(stats['total_pnl'], 80.0)

    def test_signal_without_fill_falls_back_to_one_share(self):
        self._trade('NVDA', Signal.LONG, '100', '103', None, Signal.WIN)
        self.assertEqual(_performance_stats()['total_pnl'], 3.0)

    def test_pnl_by_symbol_in_dollars(self):
        self._trade('AAPL', Signal.LONG, '100', '110', '10', Signal.WIN)
        self._trade('AAPL', Signal.LONG, '100', '98', '5', Signal.LOSS)
        self.assertIn('"pnl": 90.0', _pnl_by_symbol())


class TopBarTests(LoggedInTestCase):
    def test_paper_badge_and_running_state_on_every_page(self):
        for name in ('home', 'positions', 'orders', 'signals', 'backtests', 'settings'):
            resp = self.client.get(reverse(f'dashboard:{name}'))
            self.assertContains(resp, 'PAPER')
            self.assertContains(resp, 'Halt trading')

    def test_last_sync_shown(self):
        resp = self.client.get(reverse('dashboard:orders'))
        self.assertContains(resp, 'Not synced yet')
        PortfolioSnapshot.objects.create(cash=1, equity=1, buying_power=1)
        resp = self.client.get(reverse('dashboard:orders'))
        self.assertContains(resp, 'Synced')

    def test_no_cdn_assets(self):
        resp = self.client.get(reverse('dashboard:home'))
        self.assertNotContains(resp, 'cdn.tailwindcss.com')
        self.assertNotContains(resp, 'unpkg.com')
        self.assertNotContains(resp, 'hx-trigger="load')

    def test_status_bar_partial_keeps_page_as_next(self):
        resp = self.client.get(reverse('dashboard:htmx_status_bar'),
                               HTTP_HX_REQUEST='true', HTTP_HX_CURRENT_URL='http://testserver/orders/?q=x')
        self.assertContains(resp, 'id="status-bar"')
        self.assertContains(resp, 'Halt trading')
        self.assertContains(resp, 'name="next" value="/orders/?q=x"')


class ToggleTradingTests(LoggedInTestCase):
    def test_halt_then_resume(self):
        url = reverse('dashboard:toggle_trading')
        resp = self.client.post(url, {'next': reverse('dashboard:orders')})
        self.assertRedirects(resp, reverse('dashboard:orders'))
        self.assertFalse(get_active_config().enabled)
        resp = self.client.get(reverse('dashboard:orders'))
        self.assertContains(resp, 'Resume trading')
        self.assertContains(resp, 'Halted')

        self.client.post(url)
        self.assertTrue(get_active_config().enabled)

    def test_get_not_allowed(self):
        self.assertEqual(self.client.get(reverse('dashboard:toggle_trading')).status_code, 405)
        self.assertTrue(get_active_config().enabled)

    def test_offsite_next_is_ignored(self):
        resp = self.client.post(reverse('dashboard:toggle_trading'), {'next': 'https://evil.example/'})
        self.assertRedirects(resp, reverse('dashboard:home'))

    def test_requires_login(self):
        self.client.logout()
        self.client.post(reverse('dashboard:toggle_trading'))
        self.assertTrue(get_active_config().enabled)


class SettingsCopyTests(LoggedInTestCase):
    def test_no_real_orders_wording_and_no_shadow_toggle(self):
        config = get_active_config()
        config.auto_trade = True
        config.save()
        resp = self.client.get(reverse('dashboard:settings'))
        self.assertNotContains(resp, 'real orders')
        self.assertNotContains(resp, 'name="shadow_mode"')


class EquitySeriesTests(TestCase):
    def test_uses_full_history_one_point_per_day(self):
        import datetime

        from django.utils import timezone

        from .views import _equity_series

        # 600 snapshots over 6 days: every day must appear, latest value per day.
        start = timezone.now() - datetime.timedelta(days=6)
        for i in range(600):
            snap = PortfolioSnapshot.objects.create(cash=1, equity=1000 + i, buying_power=1)
            PortfolioSnapshot.objects.filter(pk=snap.pk).update(
                created_at=start + datetime.timedelta(minutes=14 * i))
        series = _equity_series()
        self.assertEqual(series[-1]['value'], 1599.0)
        self.assertEqual(len(series), len({p['time'] for p in series}))
        self.assertGreaterEqual(len(series), 6)

    def test_spy_series_from_bars(self):
        import datetime

        from django.utils import timezone

        from market.models import Bar, Symbol

        from .views import _equity_chart_data

        PortfolioSnapshot.objects.create(cash=1, equity=100, buying_power=1)
        spy = Symbol.objects.create(ticker='SPY')
        Bar.objects.create(symbol=spy, timestamp=timezone.now(), open=1, high=1, low=1, close=600.5,
                           volume=1, timeframe=Bar.TIMEFRAME_1D)
        Bar.objects.create(symbol=spy, timestamp=timezone.now() - datetime.timedelta(days=30), open=1,
                           high=1, low=1, close=500, volume=1, timeframe=Bar.TIMEFRAME_1D)
        data = _equity_chart_data()
        self.assertEqual([p['value'] for p in data['spy']], [600.5])  # only from first equity day


class ModelHealthTests(TestCase):
    def _report(self, tmp, v1):
        import json
        from pathlib import Path
        (Path(tmp) / 'eval_20261203_101500.json').write_text(json.dumps({'variants': {'v1': v1}}))

    def _health(self, tmp):
        from pathlib import Path
        from unittest import mock

        from . import model_health
        with mock.patch.object(model_health, '_reports_dir', return_value=Path(tmp)):
            return model_health.live_model_health()

    def test_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._health(tmp)['status'], 'missing')

    def test_fail_and_pass(self):
        import tempfile
        folds = [{}] * 5
        with tempfile.TemporaryDirectory() as tmp:
            self._report(tmp, {'summary': {'auc_up_edge': 0.501}, 'folds': folds,
                               'beat_ew_folds': 0, 'alpha': {'alpha_t': -1.55}})
            h = self._health(tmp)
            self.assertEqual(h['status'], 'fail')
            self.assertEqual(h['report_date'], '2026-12-03')
        with tempfile.TemporaryDirectory() as tmp:
            self._report(tmp, {'summary': {'auc_up_edge': 0.56}, 'folds': folds,
                               'beat_ew_folds': 4, 'alpha': {'alpha_t': 2.4}})
            self.assertEqual(self._health(tmp)['status'], 'pass')


class OverviewTests(LoggedInTestCase):
    def test_empty_overview_renders(self):
        resp = self.client.get(reverse('dashboard:home'))
        self.assertContains(resp, 'No portfolio data yet')
        self.assertContains(resp, 'Needs attention')

    def test_attention_flags_halt_and_near_stop(self):
        config = get_active_config()
        config.enabled = False
        config.stop_loss_pct = Decimal('2')
        config.save()
        PortfolioSnapshot.objects.create(cash=1000, equity=10000, buying_power=1000)
        Position.objects.create(symbol='XOM', qty=Decimal('10'), avg_entry_price=Decimal('100'),
                                current_price=Decimal('98'), unrealized_pnl=Decimal('-20'))
        resp = self.client.get(reverse('dashboard:home'))
        self.assertContains(resp, 'Trading is halted')
        self.assertContains(resp, '1 position near stop loss')
        self.assertContains(resp, 'XOM -2.0%')
        self.assertContains(resp, 'No SPY bars stored')

    def test_kpi_refresh_partial(self):
        PortfolioSnapshot.objects.create(cash=1000, equity=10000, buying_power=2000, daily_pnl=Decimal('-50'))
        resp = self.client.get(reverse('dashboard:htmx_portfolio_stats'))
        self.assertContains(resp, 'id="portfolio-stats"')
        self.assertContains(resp, '10,000.00')

    def test_panels_have_ids_for_auto_refresh(self):
        resp = self.client.get(reverse('dashboard:home'))
        for panel_id in ('ov-regime', 'ov-attn', 'ov-trades', 'ov-pnl', 'ov-news', 'ov-model'):
            self.assertContains(resp, f'id="{panel_id}"')
        self.assertContains(resp, 'hx-select-oob="#ov-regime,#ov-attn,#ov-trades,#ov-pnl,#ov-news,#ov-model"')


class PortfolioPagesTests(LoggedInTestCase):
    def test_orders_search_and_paging(self):
        for i in range(60):
            Order.objects.create(symbol='AAPL' if i % 2 else 'MSFT', side=Order.BUY, qty=1, status=Order.FILLED)
        resp = self.client.get(reverse('dashboard:orders'))
        self.assertContains(resp, '1–50 of 60')
        resp = self.client.get(reverse('dashboard:orders') + '?q=msf')
        self.assertEqual(len(resp.context['orders']), 30)
        self.assertNotContains(resp, '>AAPL<')

    def test_signals_filter_keeps_search(self):
        Signal.objects.create(symbol='NVDA', direction=Signal.LONG, confidence=61)
        Signal.objects.create(symbol='NVDA', direction=Signal.SHORT, confidence=58)
        resp = self.client.get(reverse('dashboard:signals') + '?q=NVDA&direction=LONG')
        self.assertEqual(len(resp.context['signals']), 1)
        self.assertContains(resp, '?direction=SHORT&amp;q=NVDA')

    def test_positions_weight(self):
        PortfolioSnapshot.objects.create(cash=1, equity=Decimal('10000'), buying_power=1)
        Position.objects.create(symbol='AAPL', qty=Decimal('5'), avg_entry_price=Decimal('100'),
                                current_price=Decimal('120'), unrealized_pnl=Decimal('100'))
        pos = _positions_context()['positions'][0]
        self.assertAlmostEqual(float(pos.weight_pct), 6.0)
        resp = self.client.get(reverse('dashboard:positions'))
        self.assertContains(resp, 'aria-current="page">Portfolio')

    def test_news_page(self):
        resp = self.client.get(reverse('dashboard:news'))
        self.assertContains(resp, 'No news yet')


class ResearchTests(LoggedInTestCase):
    def setUp(self):
        super().setUp()
        import datetime

        from django.utils import timezone

        from market.models import Bar, Symbol

        sym = Symbol.objects.create(ticker='NVDA')
        now = timezone.now()
        for i in range(5):
            Bar.objects.create(symbol=sym, timestamp=now - datetime.timedelta(days=5 - i), open=100 + i,
                               high=101 + i, low=99 + i, close=100.5 + i, volume=1000, timeframe=Bar.TIMEFRAME_1D)
        sig = Signal.objects.create(symbol='NVDA', direction=Signal.LONG, confidence=63.25, acted_on=True)
        Signal.objects.filter(pk=sig.pk).update(created_at=now - datetime.timedelta(days=3))
        Signal.objects.create(symbol='NVDA', direction=Signal.SHORT, confidence=51, acted_on=False)

    def test_page_has_candles_and_only_acted_markers(self):
        resp = self.client.get(reverse('dashboard:research_symbol', args=['nvda']))
        self.assertEqual(resp.status_code, 200)
        data = resp.context['chart_data']
        self.assertEqual(len(data['candles']), 5)
        self.assertEqual([m['direction'] for m in data['markers']], ['LONG'])
        self.assertContains(resp, 'Run model')
        self.assertNotContains(resp, 'tradingview')

    def test_default_symbol_and_empty_universe(self):
        resp = self.client.get(reverse('dashboard:research'))
        self.assertEqual(resp.context['selected'], 'NVDA')
        from market.models import Symbol
        Symbol.objects.all().delete()
        resp = self.client.get(reverse('dashboard:research'))
        self.assertContains(resp, 'No symbols yet')

    def test_old_urls_redirect(self):
        self.assertRedirects(self.client.get(reverse('dashboard:market') + '?symbol=aapl'),
                             reverse('dashboard:research_symbol', args=['AAPL']), fetch_redirect_response=False)
        self.assertRedirects(self.client.post(reverse('dashboard:query'), {'ticker': 'msft'}),
                             reverse('dashboard:research_symbol', args=['MSFT']), fetch_redirect_response=False)

    def test_predict_partial(self):
        from unittest import mock
        fake = {'ticker': 'NVDA', 'direction': 'LONG', 'confidence': 58.7, 'features': {'rsi_14': 63.2},
                'drivers': [{'feature': 'ret_10d', 'shap': 0.041}], 'sentiment': None}
        with mock.patch('dashboard.views._predict_symbol', return_value=fake):
            resp = self.client.post(reverse('dashboard:research_predict', args=['NVDA']))
        self.assertContains(resp, '58.7%')
        self.assertContains(resp, "won't trade")
        self.assertContains(resp, 'ret_10d')
        self.assertEqual(self.client.get(reverse('dashboard:research_predict', args=['NVDA'])).status_code, 405)


class BacktestPageTests(LoggedInTestCase):
    def _run(self, **metrics):
        import datetime

        from strategy.models import BacktestRun
        return BacktestRun.objects.create(
            symbols=['AAPL', 'MSFT'], start_date=datetime.date(2020, 1, 1), end_date=datetime.date(2024, 12, 31),
            windows=3, initial_cash=100000, final_equity=150000, total_return_pct=50, sharpe_ratio=0.9,
            max_drawdown_pct=-20, total_trades=1200, metrics_json=metrics, model_version='lgbm_x.pkl')

    def test_list_and_detail(self):
        stats = lambda c: {'total_return_pct': c * 4, 'cagr_pct': c, 'sharpe': 0.8, 'max_drawdown_pct': -25.0, 'days': 1000}
        run = self._run(comparison={'strategy': stats(10.0), 'spy_buy_hold': stats(12.5), 'symbols_buy_hold': stats(9.0)},
                        equity_curve=[['2020-01-02', 100000.0], ['2024-12-31', 150000.0]],
                        pybroker={'sharpe': 0.91, 'max_drawdown_date': '2022-06-16'})
        resp = self.client.get(reverse('dashboard:backtests'))
        self.assertContains(resp, '-2.50 pts')
        self.assertContains(resp, 'No evaluation yet')
        resp = self.client.get(reverse('dashboard:backtest_detail', args=[run.run_id]))
        self.assertContains(resp, 'vs SPY -2.50 pts/yr')
        self.assertContains(resp, 'vs equal-weight +1.00 pts/yr')
        self.assertContains(resp, 'curve-data')
        self.assertContains(resp, 'max_drawdown_date')

    def test_sma_run_without_spy(self):
        run = self._run(strategy='sma_crossover', params={'fast': 20, 'slow': 50},
                        comparison={'strategy': {'total_return_pct': 1, 'cagr_pct': 1, 'sharpe': 1, 'max_drawdown_pct': -1}})
        resp = self.client.get(reverse('dashboard:backtest_detail', args=[run.run_id]))
        self.assertContains(resp, 'Sma crossover')
        self.assertContains(resp, 'No curve stored')

    def test_evaluation_summary_card(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock

        from . import model_health
        folds = [{'fold': i, 'test_start': '2016-01-01', 'test_end': '2017-12-31', 'ic_mean': 0.05,
                  'auc_up_edge': 0.5, 'cagr_pct': 10, 'ew_bh_cagr_pct': 9} for i in range(5)]
        report = {'variants': {
            'v1': {'summary': {'auc_up_edge': 0.5}, 'folds': [{k: v for k, v in f.items() if k != 'ic_mean'} for f in folds],
                   'beat_ew_folds': 0, 'alpha': {'alpha_t': -1.55}},
            'v3_xs': {'summary': {'ic_t_pooled': 2.18}, 'folds': folds, 'beat_ew_folds': 3,
                      'alpha': {'alpha_t': 1.18},
                      'holdout': {'row': {'test_start': '2025-01-01', 'ic_mean': -0.03}}},
        }}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'eval_20261203_101500.json').write_text(json.dumps(report))
            with mock.patch.object(model_health, '_reports_dir', return_value=Path(tmp)):
                summary = model_health.evaluation_summary()
                resp = self.client.get(reverse('dashboard:backtests'))
        v3 = next(v for v in summary['variants'] if v['name'] == 'v3_xs')
        self.assertEqual([c['ok'] for c in v3['checks']], [False, False, False, False])
        self.assertEqual(v3['checks'][0]['value'], '0.050 · t 2.18')
        self.assertContains(resp, 'Fails the bar', count=2)
        self.assertContains(resp, 'live')


class EquityCurvePointsTests(TestCase):
    def test_daily_last_and_thinning(self):
        import pandas as pd

        from strategy.benchmark import equity_curve_points
        idx = pd.date_range('2024-01-01', periods=3000, freq='D')
        eq = pd.Series(range(3000), index=idx, dtype=float)
        pts = equity_curve_points(eq, max_points=1000)
        self.assertLessEqual(len(pts), 1001)
        self.assertEqual(pts[0], ['2024-01-01', 0.0])
        self.assertEqual(pts[-1][1], 2999.0)
        self.assertEqual(equity_curve_points(pd.Series(dtype=float)), [])


class SettingsPageTests(LoggedInTestCase):
    def _post(self, **overrides):
        data = {
            'enabled': 'on', 'max_position_pct': '8', 'daily_loss_cap_pct': '2', 'stop_loss_pct': '2.5',
            'min_confidence': '60', 'limit_slippage_pct': '0.05', 'take_profit_1_pct': '0',
            'take_profit_2_pct': '0', 'max_total_long_pct': '80', 'max_total_short_pct': '20',
            'max_open_positions': '7', 'congress_lookback_days': '30', 'gov_awards_lookback_days': '90',
            'gov_awards_confidence_boost': '5', 'watchlist_text': 'aapl, msft ,nvda',
            'congress_politicians_text': 'Nancy Pelosi\nDan Goldman',
        }
        data.update(overrides)
        return self.client.post(reverse('dashboard:settings'), data)

    def test_sections_and_switches(self):
        resp = self.client.get(reverse('dashboard:settings'))
        for anchor in ('trading', 'universe', 'risk', 'exposure', 'execution', 'exits', 'boosts'):
            self.assertContains(resp, f'id="{anchor}"')
        self.assertContains(resp, 'class="switch"', count=5)
        self.assertContains(resp, 'name="max_open_positions"')

    def test_save_round_trip(self):
        resp = self._post()
        self.assertRedirects(resp, reverse('dashboard:settings'))
        config = get_active_config()
        config.refresh_from_db()
        self.assertEqual(config.watchlist, ['AAPL', 'MSFT', 'NVDA'])
        self.assertEqual(config.max_open_positions, 7)
        self.assertEqual(config.max_position_pct, Decimal('8'))
        self.assertEqual(config.congress_politicians, ['Nancy Pelosi', 'Dan Goldman'])
        self.assertTrue(config.enabled)
        self.assertFalse(config.auto_trade)

    def test_invalid_input_shows_errors_and_saves_nothing(self):
        resp = self._post(max_open_positions='', stop_loss_pct='abc')
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'Nothing was saved')
        self.assertEqual(get_active_config().max_open_positions, 5)


class RunJobTests(LoggedInTestCase):
    """Run buttons on the Backtests page (dashboard/jobs.py). Commands are stubbed."""

    def setUp(self):
        super().setUp()
        from unittest import mock

        from . import jobs
        self.jobs = jobs
        self.user = get_user_model().objects.get(username='bob')
        self.user.is_staff = True
        self.user.save()
        # Never start a real background run from a test.
        patcher = mock.patch.object(jobs, '_dispatch')
        self.dispatch = patcher.start()
        self.addCleanup(patcher.stop)
        # The runner closes DB connections; inside a TestCase that would end the test transaction.
        patcher = mock.patch.object(jobs, 'close_old_connections')
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run_stub(self, job, script):
        import sys
        from unittest import mock
        with mock.patch.object(self.jobs, '_command', return_value=[sys.executable, '-c', script]):
            self.jobs.run_job(job.pk)
        job.refresh_from_db()
        return job

    def test_page_shows_run_buttons(self):
        resp = self.client.get(reverse('dashboard:backtests'))
        self.assertContains(resp, 'Evaluate model')
        self.assertContains(resp, reverse('dashboard:run_job', args=['run_sma_backtest']))
        self.assertContains(resp, 'Nothing run from here yet.')

    def test_staff_post_creates_job_with_args(self):
        from .models import Job
        with self.captureOnCommitCallbacks(execute=True):
            resp = self.client.post(
                reverse('dashboard:run_job', args=['run_sma_backtest']),
                {'run_sma_backtest-symbols': 'spy, aapl', 'run_sma_backtest-fast': '20',
                 'run_sma_backtest-slow': '100', 'run_sma_backtest-start': '2020-01-01'},
                HTTP_HX_REQUEST='true',
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get('HX-Trigger'), '{"jobs-changed": {}}')
        job = Job.objects.get()
        self.assertEqual(job.kind, 'run_sma_backtest')
        self.assertEqual(job.args, ['--symbols', 'SPY', 'AAPL', '--start', '2020-01-01',
                                    '--fast', '20', '--slow', '100'])
        self.assertEqual(job.requested_by, self.user)
        self.dispatch.assert_called_once_with(job.pk)

    def test_non_staff_is_refused(self):
        from .models import Job
        self.user.is_staff = False
        self.user.save()
        resp = self.client.post(reverse('dashboard:run_job', args=['run_backtest']),
                                {'run_backtest-windows': '3'})
        self.assertEqual(resp.status_code, 403)
        self.assertFalse(Job.objects.exists())

    def test_unknown_command_and_get_are_refused(self):
        self.assertEqual(self.client.post(reverse('dashboard:run_job', args=['train_model'])).status_code, 404)
        self.assertEqual(self.client.get(reverse('dashboard:run_job', args=['run_backtest'])).status_code, 405)

    def test_invalid_input_never_reaches_the_command(self):
        from .models import Job
        url = reverse('dashboard:run_job', args=['run_sma_backtest'])
        resp = self.client.post(url, {'run_sma_backtest-symbols': 'AAPL; rm -rf /',
                                      'run_sma_backtest-fast': '50', 'run_sma_backtest-slow': '200'},
                                HTTP_HX_REQUEST='true')
        self.assertContains(resp, 'Not a ticker')
        resp = self.client.post(url, {'run_sma_backtest-symbols': 'AAPL',
                                      'run_sma_backtest-fast': '200', 'run_sma_backtest-slow': '50'},
                                HTTP_HX_REQUEST='true')
        self.assertContains(resp, 'Fast SMA must be shorter')
        self.assertFalse(Job.objects.exists())

    def test_one_job_per_kind(self):
        from .models import Job
        self.jobs.submit('run_backtest', [], self.user)
        with self.assertRaises(self.jobs.JobBusy):
            self.jobs.submit('run_backtest', [], self.user)
        # A different kind can run alongside.
        self.jobs.submit('evaluate_model', [], self.user)
        self.assertEqual(Job.objects.count(), 2)

        resp = self.client.post(reverse('dashboard:run_job', args=['run_backtest']),
                                {'run_backtest-windows': '3'}, HTTP_HX_REQUEST='true')
        self.assertContains(resp, 'already queued')

    def test_success_links_to_saved_backtest(self):
        job = self.jobs.submit('run_sma_backtest', ['--symbols', 'SPY'], self.user)
        run_id = '12345678-1234-5678-1234-567812345678'
        job = self._run_stub(job, f'print("working"); print("BacktestRun saved: {run_id}")')
        self.assertEqual(job.status, 'done')
        self.assertEqual(job.returncode, 0)
        self.assertEqual(job.result_url, reverse('dashboard:backtest_detail', args=[run_id]))
        self.assertIn('working', job.log_tail)
        self.assertIsNotNone(job.finished_at)

    def test_evaluation_report_links_to_backtests_page(self):
        job = self.jobs.submit('evaluate_model', [], self.user)
        job = self._run_stub(job, 'print("Report: /x/reports/eval_20261203_101500.json")')
        self.assertEqual(job.status, 'done')
        self.assertTrue(job.result_url.endswith('#eval-title'))

    def test_nonzero_exit_fails_with_last_line(self):
        job = self.jobs.submit('run_sma_backtest', ['--symbols', 'SPY'], self.user)
        job = self._run_stub(job, 'import sys; print("CommandError: No stored daily bars"); sys.exit(1)')
        self.assertEqual(job.status, 'failed')
        self.assertIn('No stored daily bars', job.error)

    def test_exit_zero_without_result_fails(self):
        # evaluate_model prints "SPY download failed. Aborting." and returns 0.
        job = self.jobs.submit('evaluate_model', [], self.user)
        job = self._run_stub(job, 'print("SPY download failed. Aborting.")')
        self.assertEqual(job.status, 'failed')
        self.assertIn('SPY download failed', job.error)

    def test_jobs_left_by_restart_are_marked_failed(self):
        from datetime import timedelta

        from django.utils import timezone

        from .models import Job
        old = timezone.now() - timedelta(minutes=5)
        stale = Job.objects.create(kind='run_backtest', status='running', started_at=old, heartbeat_at=old)
        fresh = Job.objects.create(kind='evaluate_model', status='running',
                                   started_at=timezone.now(), heartbeat_at=timezone.now())
        resp = self.client.get(reverse('dashboard:htmx_jobs'))
        stale.refresh_from_db()
        fresh.refresh_from_db()
        self.assertEqual(stale.status, 'failed')
        self.assertIn('server stopped', stale.error)
        self.assertEqual(fresh.status, 'running')
        # Still one active job, so the panel keeps polling.
        self.assertContains(resp, 'every 3s')

    def test_finished_watched_job_refreshes_results(self):
        from .models import Job
        job = Job.objects.create(kind='run_backtest', status='done')
        resp = self.client.get(reverse('dashboard:htmx_jobs'), {'watch': f'{job.pk},'})
        self.assertIn('jobs-finished', resp.headers.get('HX-Trigger', ''))
        resp = self.client.get(reverse('dashboard:htmx_jobs'))
        self.assertNotIn('HX-Trigger', resp.headers)

    def test_panel_stops_polling_when_idle(self):
        from .models import Job
        Job.objects.create(kind='run_backtest', status='done')
        resp = self.client.get(reverse('dashboard:htmx_jobs'))
        self.assertNotContains(resp, 'every 3s')
