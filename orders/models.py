from django.db import models


class Order(models.Model):
    BUY = 'buy'
    SELL = 'sell'
    SIDE_CHOICES = [(BUY, 'Buy'), (SELL, 'Sell')]

    PENDING = 'pending'
    FILLED = 'filled'
    CANCELLED = 'cancelled'
    REJECTED = 'rejected'
    BLOCKED = 'blocked'
    STATUS_CHOICES = [
        (PENDING, 'Pending'),
        (FILLED, 'Filled'),
        (CANCELLED, 'Cancelled'),
        (REJECTED, 'Rejected'),
        (BLOCKED, 'Blocked by risk engine'),
    ]

    signal = models.ForeignKey(
        'strategy.Signal',
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='orders',
    )
    symbol = models.CharField(max_length=10)
    side = models.CharField(max_length=4, choices=SIDE_CHOICES)
    qty = models.DecimalField(max_digits=10, decimal_places=4)
    filled_price = models.DecimalField(max_digits=12, decimal_places=4, null=True, blank=True)
    broker_order_id = models.CharField(max_length=100, blank=True)
    status = models.CharField(max_length=10, choices=STATUS_CHOICES, default=PENDING)
    blocked_reason = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [models.Index(fields=['symbol', 'created_at'])]

    def __str__(self):
        return f'{self.side.upper()} {self.qty} {self.symbol} [{self.status}]'


class Position(models.Model):
    symbol = models.CharField(max_length=10, unique=True)
    qty = models.DecimalField(max_digits=10, decimal_places=4)
    avg_entry_price = models.DecimalField(max_digits=12, decimal_places=4)
    current_price = models.DecimalField(max_digits=12, decimal_places=4, default=0)
    unrealized_pnl = models.DecimalField(max_digits=12, decimal_places=4, default=0)
    tp1_hit = models.BooleanField(default=False, help_text='First take-profit level has been triggered.')
    tp2_hit = models.BooleanField(default=False, help_text='Second take-profit level has been triggered.')
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f'{self.symbol} x{self.qty} (PnL: {self.unrealized_pnl})'


class PortfolioSnapshot(models.Model):
    cash = models.DecimalField(max_digits=14, decimal_places=2)
    equity = models.DecimalField(max_digits=14, decimal_places=2)
    buying_power = models.DecimalField(max_digits=14, decimal_places=2)
    daily_pnl = models.DecimalField(max_digits=14, decimal_places=4, default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'Portfolio ${self.equity} @ {self.created_at:%Y-%m-%d %H:%M}'
