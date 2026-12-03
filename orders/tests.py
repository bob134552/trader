from unittest.mock import patch

from django.test import TestCase

from orders.executor import calculate_qty
from orders.models import PortfolioSnapshot, Position
from strategy.models import Signal

PRICE = 'market.services.alpaca.get_latest_price'


class CalculateQtyTests(TestCase):
    def setUp(self):
        self.signal = Signal.objects.create(symbol='AAPL', direction=Signal.LONG, confidence=75)
        self.snapshot = PortfolioSnapshot.objects.create(
            cash=100_000, equity=100_000, buying_power=100_000,
        )

    @patch(PRICE, return_value=100.0)
    def test_full_confidence_uses_max_position(self, _):
        self.assertEqual(calculate_qty(self.signal, self.snapshot, 10.0), 100)

    @patch(PRICE, return_value=100.0)
    def test_size_scales_with_confidence(self, _):
        self.assertEqual(calculate_qty(self.signal, self.snapshot, 10.0, confidence=60), 60)

    @patch(PRICE, return_value=100.0)
    def test_confidence_is_clamped(self, _):
        self.assertEqual(calculate_qty(self.signal, self.snapshot, 10.0, confidence=250), 100)
        self.assertEqual(calculate_qty(self.signal, self.snapshot, 10.0, confidence=-5), 0)

    @patch(PRICE, return_value=100.0)
    def test_existing_position_reduces_qty(self, _):
        Position.objects.create(symbol='AAPL', qty=40, avg_entry_price=90, current_price=100)
        self.assertEqual(calculate_qty(self.signal, self.snapshot, 10.0), 60)

    @patch(PRICE, return_value=100.0)
    def test_full_position_gives_zero(self, _):
        Position.objects.create(symbol='AAPL', qty=150, avg_entry_price=90, current_price=100)
        self.assertEqual(calculate_qty(self.signal, self.snapshot, 10.0), 0)

    @patch(PRICE, return_value=None)
    def test_missing_price_gives_zero(self, _):
        self.assertEqual(calculate_qty(self.signal, self.snapshot, 10.0), 0)


class PaperOnlyTests(TestCase):
    def test_executor_client_ignores_alpaca_paper_false(self):
        from unittest import mock
        import orders.executor as ex
        env = {'ALPACA_API_KEY': 'k', 'ALPACA_SECRET_KEY': 's', 'ALPACA_PAPER': 'false'}
        with mock.patch.dict('os.environ', env), \
                mock.patch.object(ex, 'TradingClient') as tc, \
                mock.patch.object(ex, '_trading_client', None):
            ex._get_trading_client()
        tc.assert_called_once_with('k', 's', paper=True)
