from django.db import models


class StrategyConfig(models.Model):
    name = models.CharField(max_length=100, unique=True, default='default')
    watchlist = models.JSONField(default=list)  # e.g. ['AAPL', 'TSLA']
    max_position_pct = models.DecimalField(max_digits=5, decimal_places=2, default='10.00')
    daily_loss_cap_pct = models.DecimalField(max_digits=5, decimal_places=2, default='2.00')
    stop_loss_pct = models.DecimalField(max_digits=5, decimal_places=2, default='2.00')
    min_confidence = models.DecimalField(max_digits=5, decimal_places=2, default='60.00')
    auto_trade = models.BooleanField(default=False)
    enabled = models.BooleanField(default=True)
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
