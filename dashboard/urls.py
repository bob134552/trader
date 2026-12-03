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
    path('backtests/<uuid:run_id>/', views.backtest_detail, name='backtest_detail'),
    path('backtests/run/<str:kind>/', views.run_job, name='run_job'),
    path('research/', views.research, name='research'),
    path('research/<str:symbol>/', views.research, name='research_symbol'),
    path('research/<str:symbol>/predict/', views.research_predict, name='research_predict'),
    path('settings/', views.settings_view, name='settings'),
    path('trading/toggle/', views.toggle_trading, name='toggle_trading'),
    path('query/', views.query_model, name='query'),
    # HTMX partials
    path('htmx/portfolio-stats/', views.htmx_portfolio_stats, name='htmx_portfolio_stats'),
    path('htmx/equity-chart/', views.htmx_equity_chart, name='htmx_equity_chart'),
    path('htmx/status-bar/', views.htmx_status_bar, name='htmx_status_bar'),
    path('htmx/jobs/', views.htmx_jobs, name='htmx_jobs'),
    path('htmx/positions-table/', views.htmx_positions_table, name='htmx_positions_table'),
    path('positions/<str:symbol>/close/', views.close_position, name='close_position'),
    path('positions/close-profitable/', views.close_all_profitable, name='close_all_profitable'),
    # Market watch
    path('market/', views.market_watch, name='market'),
    path('htmx/stock-snapshot/<str:symbol>/', views.htmx_stock_snapshot, name='htmx_stock_snapshot'),
]
