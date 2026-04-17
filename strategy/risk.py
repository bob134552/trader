"""
Risk engine: validates signals against configurable safety rules before any order is placed.

Every rule raises RiskVeto with a human-readable reason on failure.
RiskEngine.check() catches all vetoes and returns (approved, reason) so callers
never need to handle exceptions directly.
"""

import logging
from decimal import Decimal

from orders.models import PortfolioSnapshot, Position
from strategy.models import Signal, StrategyConfig

logger = logging.getLogger(__name__)


class RiskVeto(Exception):
    """Raised by individual rule checks to abort signal approval."""


class RiskEngine:
    def __init__(self, config: StrategyConfig):
        self.config = config

    def check(self, signal: Signal, snapshot: PortfolioSnapshot) -> tuple[bool, str]:
        """
        Run all rules against the signal and latest portfolio snapshot.

        Returns:
            (True, '')           if all rules pass
            (False, reason_str)  if any rule vetoes the signal
        """
        try:
            self._check_strategy_enabled()
            self._check_auto_trade()
            self._check_hold(signal)
            self._check_confidence(signal)
            self._check_symbol_in_watchlist(signal)
            self._check_daily_loss_cap(snapshot)
            self._check_position_size(signal, snapshot)
        except RiskVeto as exc:
            reason = str(exc)
            logger.info('Signal %s %s vetoed: %s', signal.symbol, signal.direction, reason)
            return False, reason

        return True, ''

    # --- individual rules ---------------------------------------------------

    def _check_strategy_enabled(self):
        if not self.config.enabled:
            raise RiskVeto('Strategy is disabled')

    def _check_auto_trade(self):
        if not self.config.auto_trade:
            raise RiskVeto('Auto-trade is off: signal logged as suggestion only')

    def _check_hold(self, signal: Signal):
        if signal.direction == Signal.HOLD:
            raise RiskVeto('Signal direction is HOLD: no action taken')

    def _check_confidence(self, signal: Signal):
        min_conf = float(self.config.min_confidence)
        if signal.confidence < min_conf:
            raise RiskVeto(
                f'Confidence {signal.confidence:.1f}% below minimum {min_conf:.1f}%'
            )

    def _check_symbol_in_watchlist(self, signal: Signal):
        # Empty watchlist means "scan all active symbols" — no restriction.
        if self.config.watchlist and signal.symbol not in self.config.watchlist:
            raise RiskVeto(f'{signal.symbol} is not in the watchlist')

    def _check_daily_loss_cap(self, snapshot: PortfolioSnapshot):
        equity = float(snapshot.equity)
        if equity <= 0:
            raise RiskVeto('Portfolio equity is zero or negative')

        daily_pnl = float(snapshot.daily_pnl)
        if daily_pnl >= 0:
            return  # profitable day, no cap issue

        loss_pct = abs(daily_pnl) / equity * 100
        cap_pct = float(self.config.daily_loss_cap_pct)
        if loss_pct >= cap_pct:
            raise RiskVeto(
                f'Daily loss cap reached: {loss_pct:.2f}% >= {cap_pct:.2f}%'
            )

    def _check_position_size(self, signal: Signal, snapshot: PortfolioSnapshot):
        equity = float(snapshot.equity)
        if equity <= 0:
            raise RiskVeto('Portfolio equity is zero or negative')

        try:
            position = Position.objects.get(symbol=signal.symbol)
            position_value = float(position.qty) * float(position.current_price)
            position_pct = position_value / equity * 100
            max_pct = float(self.config.max_position_pct)
            if position_pct >= max_pct:
                raise RiskVeto(
                    f'{signal.symbol} position {position_pct:.2f}% >= max {max_pct:.2f}%'
                )
        except Position.DoesNotExist:
            pass  # No existing position: new entry is allowed


def get_active_config() -> StrategyConfig:
    """
    Return the active StrategyConfig. Creates a default one if none exists.
    """
    config, _ = StrategyConfig.objects.get_or_create(name='default')
    return config
