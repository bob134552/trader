import json

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django_htmx.http import trigger_client_event

from orders.models import Order, PortfolioSnapshot, Position
from strategy.models import Signal, StrategyConfig
from strategy.risk import get_active_config

from .forms import StrategyConfigForm


@login_required
def home(request):
    snapshot = PortfolioSnapshot.objects.first()
    context = {'snapshot': snapshot}
    return render(request, 'dashboard/home.html', context)


@login_required
def positions(request):
    positions_qs = Position.objects.all().order_by('symbol')
    context = {'positions': positions_qs}
    return render(request, 'dashboard/positions.html', context)


@login_required
def orders(request):
    status_filter = request.GET.get('status', '')
    qs = Order.objects.select_related('signal').order_by('-created_at')
    if status_filter:
        qs = qs.filter(status=status_filter)
    context = {
        'orders': qs[:200],
        'status_filter': status_filter,
        'status_choices': Order.STATUS_CHOICES,
    }
    return render(request, 'dashboard/orders.html', context)


@login_required
def signals(request):
    direction_filter = request.GET.get('direction', '')
    qs = Signal.objects.order_by('-created_at')
    if direction_filter:
        qs = qs.filter(direction=direction_filter)
    context = {
        'signals': qs[:200],
        'direction_filter': direction_filter,
        'signal_directions': Signal.DIRECTION_CHOICES,
    }
    return render(request, 'dashboard/signals.html', context)


@login_required
def settings_view(request):
    config = get_active_config()
    if request.method == 'POST':
        form = StrategyConfigForm(request.POST, instance=config)
        if form.is_valid():
            form.save()
            messages.success(request, 'Settings saved.')
            return redirect('dashboard:settings')
    else:
        form = StrategyConfigForm(instance=config)
    return render(request, 'dashboard/settings.html', {'form': form, 'config': config})


# --- HTMX partials -----------------------------------------------------------

@login_required
def htmx_portfolio_stats(request):
    snapshot = PortfolioSnapshot.objects.first()
    return render(request, 'dashboard/partials/portfolio_stats.html', {'snapshot': snapshot})


@login_required
def htmx_equity_chart(request):
    snapshots = PortfolioSnapshot.objects.order_by('created_at')[:500]
    chart_data = [
        {'time': s.created_at.strftime('%Y-%m-%d'), 'value': float(s.equity)}
        for s in snapshots
    ]
    # Deduplicate by date (keep last value per day for daily chart).
    seen = {}
    for point in chart_data:
        seen[point['time']] = point['value']
    deduped = [{'time': t, 'value': v} for t, v in sorted(seen.items())]
    return render(
        request,
        'dashboard/partials/equity_chart.html',
        {'chart_data_json': json.dumps(deduped)},
    )


@login_required
def htmx_positions_table(request):
    positions_qs = Position.objects.all().order_by('symbol')
    return render(request, 'dashboard/partials/positions_table.html', {'positions': positions_qs})


@login_required
def close_position(request, symbol):
    if request.method != 'POST':
        return HttpResponse(status=405)

    import os
    from alpaca.trading import TradingClient
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest

    api_key = os.environ.get('ALPACA_API_KEY', '')
    secret_key = os.environ.get('ALPACA_SECRET_KEY', '')
    paper = os.environ.get('ALPACA_PAPER', 'True').lower() == 'true'

    try:
        client = TradingClient(api_key, secret_key, paper=paper)
        client.close_position(symbol)
        messages.success(request, f'{symbol} position closed.')
    except Exception as exc:
        messages.error(request, f'Failed to close {symbol}: {exc}')

    if request.htmx:
        response = HttpResponse()
        trigger_client_event(response, 'positionsClosed', {})
        return response

    return redirect('dashboard:positions')
