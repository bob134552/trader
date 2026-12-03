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
