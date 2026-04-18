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
