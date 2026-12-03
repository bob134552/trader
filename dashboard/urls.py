from django.urls import path

from . import views

app_name = 'dashboard'

urlpatterns = [
    path('', views.home, name='home'),
    path('positions/', views.positions, name='positions'),
    path('orders/', views.orders, name='orders'),
    path('signals/', views.signals, name='signals'),
    path('news/', views.news, name='news'),
    path('backtests/', views.backtests, name='backtests'),
    path('settings/', views.settings_view, name='settings'),
    path('trading/toggle/', views.toggle_trading, name='toggle_trading'),
    path('query/', views.query_model, name='query'),
    # HTMX partials
    path('htmx/portfolio-stats/', views.htmx_portfolio_stats, name='htmx_portfolio_stats'),
    path('htmx/equity-chart/', views.htmx_equity_chart, name='htmx_equity_chart'),
    path('htmx/positions-table/', views.htmx_positions_table, name='htmx_positions_table'),
    path('positions/<str:symbol>/close/', views.close_position, name='close_position'),
    path('positions/close-profitable/', views.close_all_profitable, name='close_all_profitable'),
    # Market watch
    path('market/', views.market_watch, name='market'),
    path('htmx/stock-snapshot/<str:symbol>/', views.htmx_stock_snapshot, name='htmx_stock_snapshot'),
]
