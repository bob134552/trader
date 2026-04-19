import uuid

from django.db import models


class StrategyConfig(models.Model):
    name = models.CharField(max_length=100, unique=True, default='default')
    watchlist = models.JSONField(default=list)  # e.g. ['AAPL', 'TSLA']
    max_position_pct = models.DecimalField(max_digits=5, decimal_places=2, default='10.00')
    daily_loss_cap_pct = models.DecimalField(max_digits=5, decimal_places=2, default='2.00')
    stop_loss_pct = models.DecimalField(max_digits=5, decimal_places=2, default='2.00')
    min_confidence = models.DecimalField(max_digits=5, decimal_places=2, default='60.00')
    max_open_positions = models.IntegerField(default=5)
    auto_trade = models.BooleanField(default=False)
    enabled = models.BooleanField(default=True)
    trading_halted = models.BooleanField(default=False)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return self.name


class Signal(models.Model):
    LONG = 'LONG'
    SHORT = 'SHORT'
    HOLD = 'HOLD'
    DIRECTION_CHOICES = [
        (LONG, 'Long'),
        (SHORT, 'Short'),
        (HOLD, 'Hold'),
    ]

    WIN = 'win'
    LOSS = 'loss'
    OUTCOME_CHOICES = [
        (WIN, 'Win'),
        (LOSS, 'Loss'),
    ]

    symbol = models.CharField(max_length=10)
    direction = models.CharField(max_length=5, choices=DIRECTION_CHOICES)
    confidence = models.FloatField()
    features = models.JSONField(default=dict)  # indicator snapshot at signal time
    acted_on = models.BooleanField(default=False)
    blocked_reason = models.CharField(max_length=255, blank=True)
    outcome = models.CharField(
        max_length=4,
        choices=OUTCOME_CHOICES,
        null=True,
        blank=True,
        help_text='Set when the related position closes. Used for model feedback.',
    )
    entry_price = models.DecimalField(max_digits=12, decimal_places=4, null=True, blank=True)
    exit_price = models.DecimalField(max_digits=12, decimal_places=4, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=['symbol', 'created_at'])]

    def __str__(self):
        return f'{self.symbol} {self.direction} ({self.confidence:.1f}%) @ {self.created_at:%Y-%m-%d %H:%M}'


class BacktestRun(models.Model):
    run_id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    symbols = models.JSONField()
    start_date = models.DateField()
    end_date = models.DateField()
    windows = models.IntegerField()
    initial_cash = models.DecimalField(max_digits=14, decimal_places=2)
    final_equity = models.DecimalField(max_digits=14, decimal_places=2)
    total_return_pct = models.DecimalField(max_digits=10, decimal_places=4)
    sharpe_ratio = models.DecimalField(
        max_digits=8, decimal_places=4, null=True, blank=True
    )
    max_drawdown_pct = models.DecimalField(
        max_digits=8, decimal_places=4, null=True, blank=True
    )
    win_rate_pct = models.DecimalField(
        max_digits=6, decimal_places=2, null=True, blank=True
    )
    total_trades = models.IntegerField(default=0)
    metrics_json = models.JSONField(default=dict)
    model_version = models.CharField(max_length=100, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'Backtest {self.run_id} ({self.total_return_pct:+.4f}%)'
