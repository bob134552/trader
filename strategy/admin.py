from django.contrib import admin

from .models import Signal, StrategyConfig


@admin.register(StrategyConfig)
class StrategyConfigAdmin(admin.ModelAdmin):
    list_display = ('name', 'auto_trade', 'enabled', 'min_confidence', 'max_position_pct', 'daily_loss_cap_pct', 'updated_at')
    list_filter = ('auto_trade', 'enabled')


@admin.register(Signal)
class SignalAdmin(admin.ModelAdmin):
    list_display = ('symbol', 'direction', 'confidence', 'acted_on', 'blocked_reason', 'created_at')
    list_filter = ('direction', 'acted_on')
    search_fields = ('symbol',)
    ordering = ('-created_at',)
    readonly_fields = ('features',)
