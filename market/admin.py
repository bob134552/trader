from django.contrib import admin

from .models import Bar, CongressTrade, GovAward, MarketRegime, NewsArticle, NewsSentiment, Symbol


@admin.register(Symbol)
class SymbolAdmin(admin.ModelAdmin):
    list_display = ('ticker', 'name', 'active', 'created_at')
    list_filter = ('active',)
    search_fields = ('ticker', 'name')
    list_per_page = 50
    list_max_show_all = 200
    show_full_result_count = False


@admin.register(Bar)
class BarAdmin(admin.ModelAdmin):
    list_display = ('symbol', 'timeframe', 'timestamp', 'open', 'high', 'low', 'close', 'volume')
    list_filter = ('timeframe', 'symbol')
    search_fields = ('symbol__ticker',)
    ordering = ('-timestamp',)


@admin.register(NewsSentiment)
class NewsSentimentAdmin(admin.ModelAdmin):
    list_display = ('ticker', 'date', 'score', 'article_count', 'created_at')
    list_filter = ('date',)
    search_fields = ('ticker',)
    ordering = ('-date',)


@admin.register(NewsArticle)
class NewsArticleAdmin(admin.ModelAdmin):
    list_display = ('headline_short', 'tickers', 'sentiment_score', 'published_at')
    search_fields = ('headline',)
    ordering = ('-published_at',)
    readonly_fields = ('fetched_at',)

    @admin.display(description='Headline')
    def headline_short(self, obj):
        return obj.headline[:80]


@admin.register(MarketRegime)
class MarketRegimeAdmin(admin.ModelAdmin):
    list_display = ('date', 'vix_close', 'regime', 'created_at')
    list_filter = ('regime',)
    ordering = ('-date',)


@admin.register(CongressTrade)
class CongressTradeAdmin(admin.ModelAdmin):
    list_display = ('politician', 'ticker', 'trade_type', 'amount_low', 'amount_high', 'transaction_date', 'disclosure_date')
    list_filter = ('trade_type',)
    search_fields = ('politician', 'ticker')
    ordering = ('-transaction_date',)


@admin.register(GovAward)
class GovAwardAdmin(admin.ModelAdmin):
    list_display = ('ticker', 'recipient_name', 'award_type', 'amount', 'awarding_agency', 'award_date', 'fetched_at')
    list_filter = ('award_type', 'award_date')
    search_fields = ('ticker', 'recipient_name', 'awarding_agency', 'description')
    ordering = ('-award_date',)
    readonly_fields = ('fetched_at',)
