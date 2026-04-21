from django.contrib import admin

from .models import Order, PortfolioSnapshot, Position


@admin.register(Order)
class OrderAdmin(admin.ModelAdmin):
    list_display = ('symbol', 'side', 'qty', 'status', 'filled_price', 'blocked_reason', 'broker_order_id', 'created_at')
    list_filter = ('status', 'side')
    search_fields = ('symbol', 'broker_order_id')
    ordering = ('-created_at',)


@admin.register(Position)
class PositionAdmin(admin.ModelAdmin):
    list_display = ('symbol', 'qty', 'avg_entry_price', 'current_price', 'unrealized_pnl', 'tp1_hit', 'tp2_hit', 'updated_at')
    ordering = ('symbol',)


@admin.register(PortfolioSnapshot)
class PortfolioSnapshotAdmin(admin.ModelAdmin):
    list_display = ('created_at', 'equity', 'cash', 'buying_power', 'daily_pnl')
    ordering = ('-created_at',)
