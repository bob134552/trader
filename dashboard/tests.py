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
