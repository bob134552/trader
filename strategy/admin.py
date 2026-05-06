from django.contrib import admin
from django.contrib import messages

from .models import BacktestRun, Signal, StrategyConfig

_PRESETS = {
    'conservative': dict(
        max_position_pct='5.00',
        daily_loss_cap_pct='1.00',
        stop_loss_pct='1.50',
        min_confidence='65.00',
        auto_trade=False,
        enabled=True,
    ),
    'medium': dict(
        max_position_pct='10.00',
        daily_loss_cap_pct='2.00',
        stop_loss_pct='2.00',
        min_confidence='60.00',
        auto_trade=False,
        enabled=True,
    ),
    'aggressive': dict(
        max_position_pct='20.00',
        daily_loss_cap_pct='5.00',
        stop_loss_pct='3.00',
        min_confidence='55.00',
        auto_trade=False,
        enabled=True,
    ),
}


@admin.register(StrategyConfig)
class StrategyConfigAdmin(admin.ModelAdmin):
    list_display = ('name', 'auto_trade', 'enabled', 'min_confidence', 'max_position_pct', 'daily_loss_cap_pct', 'updated_at')
    list_filter = ('auto_trade', 'enabled')
    actions = ['load_presets']

    fieldsets = (
        (None, {
            'fields': ('name', 'enabled', 'auto_trade', 'watchlist'),
        }),
        ('Position & Loss Limits', {
            'fields': ('max_position_pct', 'daily_loss_cap_pct', 'stop_loss_pct', 'max_open_positions'),
        }),
        ('Signal Filtering', {
            'fields': ('min_confidence',),
        }),
        ('Congressional Trades', {
            'fields': ('congress_mode', 'congress_politicians', 'congress_lookback_days'),
            'classes': ('collapse',),
        }),
        ('Government Awards (USASpending)', {
            'fields': ('gov_awards_mode', 'gov_awards_lookback_days', 'gov_awards_confidence_boost'),
            'classes': ('collapse',),
        }),
    )

    @admin.action(description='Load conservative / medium / aggressive presets')
    def load_presets(self, request, queryset):
        created, skipped = [], []
        for name, defaults in _PRESETS.items():
            _, was_created = StrategyConfig.objects.get_or_create(name=name, defaults=defaults)
            (created if was_created else skipped).append(name)
        if created:
            self.message_user(request, f"Created presets: {', '.join(created)}", messages.SUCCESS)
        if skipped:
            self.message_user(request, f"Already exist (unchanged): {', '.join(skipped)}", messages.WARNING)


@admin.register(Signal)
class SignalAdmin(admin.ModelAdmin):
    list_display = ('symbol', 'direction', 'confidence', 'acted_on', 'outcome', 'blocked_reason', 'created_at')
    list_filter = ('direction', 'acted_on', 'outcome')
    search_fields = ('symbol',)
    ordering = ('-created_at',)
    readonly_fields = ('features', 'created_at')


@admin.register(BacktestRun)
class BacktestRunAdmin(admin.ModelAdmin):
    list_display = ('run_id', 'total_return_pct', 'sharpe_ratio', 'max_drawdown_pct', 'win_rate_pct', 'total_trades', 'created_at')
    ordering = ('-created_at',)
    readonly_fields = ('run_id', 'created_at')
