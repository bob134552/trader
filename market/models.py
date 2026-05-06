from django.db import models


class Symbol(models.Model):
    ticker = models.CharField(max_length=10, unique=True)
    name = models.CharField(max_length=100, blank=True)
    active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.ticker


class Bar(models.Model):
    TIMEFRAME_1D = '1D'
    TIMEFRAME_1H = '1H'
    TIMEFRAME_CHOICES = [
        (TIMEFRAME_1D, 'Daily'),
        (TIMEFRAME_1H, 'Hourly'),
    ]

    symbol = models.ForeignKey(Symbol, on_delete=models.CASCADE, related_name='bars')
    timestamp = models.DateTimeField()
    open = models.FloatField()
    high = models.FloatField()
    low = models.FloatField()
    close = models.FloatField()
    volume = models.BigIntegerField()
    timeframe = models.CharField(max_length=4, choices=TIMEFRAME_CHOICES, default=TIMEFRAME_1D)

    class Meta:
        unique_together = [['symbol', 'timestamp', 'timeframe']]
        indexes = [
            models.Index(fields=['symbol', 'timeframe', 'timestamp']),
        ]

    def __str__(self):
        return f'{self.symbol.ticker} {self.timestamp:%Y-%m-%d} ({self.timeframe})'


class NewsSentiment(models.Model):
    ticker = models.CharField(max_length=10, db_index=True)
    date = models.DateField()
    score = models.FloatField(help_text='Mean VADER compound score (-1.0 to +1.0)')
    article_count = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = [['ticker', 'date']]
        indexes = [models.Index(fields=['ticker', 'date'])]

    def __str__(self):
        return f'{self.ticker} {self.date} sentiment={self.score:.3f}'


class NewsArticle(models.Model):
    article_id = models.IntegerField(unique=True)  # Alpaca's numeric article ID
    headline = models.TextField()
    summary = models.TextField(blank=True)
    url = models.URLField(max_length=500, blank=True)
    tickers = models.JSONField(default=list)       # list of ticker strings
    sentiment_score = models.FloatField()
    published_at = models.DateTimeField()
    fetched_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-published_at']
        indexes = [models.Index(fields=['published_at'])]

    def __str__(self):
        return self.headline[:80]


class MarketRegime(models.Model):
    """Daily VIX-derived market regime. One record per trading day."""
    LOW = 'low'
    NORMAL = 'normal'
    HIGH = 'high'
    EXTREME = 'extreme'
    REGIME_CHOICES = [
        (LOW, 'Low (VIX < 15)'),
        (NORMAL, 'Normal (VIX 15–25)'),
        (HIGH, 'High (VIX 25–35)'),
        (EXTREME, 'Extreme (VIX > 35)'),
    ]

    date = models.DateField(unique=True)
    vix_close = models.FloatField()
    regime = models.CharField(max_length=8, choices=REGIME_CHOICES)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-date']

    def __str__(self):
        return f'{self.date} VIX={self.vix_close:.2f} ({self.regime})'


class CongressTrade(models.Model):
    """
    A single congressional stock transaction, parsed from STOCK Act disclosures.
    Sourced from the QuiverQuant API.
    """
    PURCHASE = 'purchase'
    SALE = 'sale'
    EXCHANGE = 'exchange'
    TRADE_TYPE_CHOICES = [
        (PURCHASE, 'Purchase'),
        (SALE, 'Sale'),
        (EXCHANGE, 'Exchange'),
    ]

    external_id = models.CharField(max_length=200, unique=True)
    politician = models.CharField(max_length=100, db_index=True)
    ticker = models.CharField(max_length=20, db_index=True)
    trade_type = models.CharField(max_length=10, choices=TRADE_TYPE_CHOICES)
    amount_low = models.IntegerField(default=0)
    amount_high = models.IntegerField(default=0)
    transaction_date = models.DateField()
    disclosure_date = models.DateField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-transaction_date']
        indexes = [
            models.Index(fields=['ticker', 'transaction_date']),
            models.Index(fields=['politician', 'transaction_date']),
        ]

    def __str__(self):
        return f'{self.politician} {self.trade_type} {self.ticker} on {self.transaction_date}'


class GovAward(models.Model):
    """
    A government grant, contract, or cooperative agreement awarded to a
    company tracked in the watchlist. Sourced from api.usaspending.gov.
    """
    GRANT = 'grant'
    CONTRACT = 'contract'
    DIRECT_PAYMENT = 'direct_payment'
    OTHER = 'other'
    AWARD_TYPE_CHOICES = [
        (GRANT, 'Grant'),
        (CONTRACT, 'Contract'),
        (DIRECT_PAYMENT, 'Direct Payment'),
        (OTHER, 'Other'),
    ]

    ticker = models.CharField(max_length=20, db_index=True)
    usaspending_award_id = models.CharField(max_length=100, unique=True)
    recipient_name = models.CharField(max_length=255)
    award_type = models.CharField(max_length=20, choices=AWARD_TYPE_CHOICES, default=OTHER)
    awarding_agency = models.CharField(max_length=255, blank=True)
    amount = models.DecimalField(max_digits=18, decimal_places=2, default=0)
    award_date = models.DateField()
    description = models.TextField(blank=True)
    fetched_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-award_date']
        indexes = [
            models.Index(fields=['ticker', 'award_date']),
        ]

    def __str__(self):
        return f'{self.ticker} | {self.recipient_name} | ${self.amount:,.0f} ({self.award_date})'
