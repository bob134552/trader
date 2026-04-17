from django.contrib import admin

from .models import Bar, Symbol


@admin.register(Symbol)
class SymbolAdmin(admin.ModelAdmin):
    list_display = ('ticker', 'name', 'active', 'created_at')
    list_filter = ('active',)
    search_fields = ('ticker', 'name')


@admin.register(Bar)
class BarAdmin(admin.ModelAdmin):
    list_display = ('symbol', 'timeframe', 'timestamp', 'open', 'high', 'low', 'close', 'volume')
    list_filter = ('timeframe', 'symbol')
    search_fields = ('symbol__ticker',)
    ordering = ('-timestamp',)
