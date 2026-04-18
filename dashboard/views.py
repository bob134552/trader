import json

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import HttpResponse
from django.shortcuts import redirect, render
from django_htmx.http import trigger_client_event

from market.models import Symbol
from market.services.alpaca import get_stock_snapshot
from orders.models import Order, PortfolioSnapshot, Position
from strategy.models import Signal
from strategy.risk import get_active_config

from .forms import StrategyConfigForm


@login_required
def home(request):
    from market.models import NewsArticle
    snapshot = PortfolioSnapshot.objects.first()
    ticker_filter = request.GET.get('ticker', '').upper().strip()
    news_qs = NewsArticle.objects.all()
    if ticker_filter:
        news_qs = news_qs.filter(tickers__contains=ticker_filter)
    context = {
        'snapshot': snapshot,
        'articles': list(news_qs[:100]),
        'ticker_filter': ticker_filter,
    }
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


_WATCHLIST_PRESETS = [
    # --- Equities by sector ---
    {'label': 'Mega-cap Tech',    'tickers': 'AAPL, MSFT, GOOGL, AMZN, NVDA, META, TSLA',          'group': 'Equities', 'recommended': True},
    {'label': 'Semiconductors',   'tickers': 'NVDA, AMD, INTC, QCOM, AVGO, MU, AMAT, LRCX',        'group': 'Equities'},
    {'label': 'Finance',          'tickers': 'JPM, BAC, GS, MS, WFC, C, BLK, AXP',                 'group': 'Equities'},
    {'label': 'Healthcare',       'tickers': 'JNJ, UNH, PFE, ABBV, MRK, LLY, BMY, AMGN',          'group': 'Equities'},
    {'label': 'Energy',           'tickers': 'XOM, CVX, COP, SLB, OXY, MPC, PSX, VLO',            'group': 'Equities'},
    {'label': 'Consumer',         'tickers': 'WMT, COST, TGT, HD, LOW, NKE, SBUX, MCD',           'group': 'Equities'},
    {'label': 'Industrials',      'tickers': 'CAT, DE, HON, GE, RTX, LMT, BA, UPS',               'group': 'Equities'},
    {'label': 'Real Estate',      'tickers': 'AMT, PLD, EQIX, SPG, PSA, O, DLR, WELL',            'group': 'Equities'},
    # --- ETFs ---
    {'label': 'Broad Market',     'tickers': 'SPY, QQQ, IWM, DIA, VTI',                           'group': 'ETFs', 'recommended': True},
    {'label': 'Sector ETFs',      'tickers': 'XLK, XLF, XLE, XLV, XLY, XLP, XLI, XLB, XLRE, XLU', 'group': 'ETFs'},
    {'label': 'High Return',      'tickers': 'TQQQ, UPRO, SOXL, LABU, NAIL, FNGU',               'group': 'ETFs'},
    {'label': 'Dividend/Income',  'tickers': 'VYM, SCHD, HDV, DVY, JEPI, JEPQ, DIVO',            'group': 'ETFs'},
    {'label': 'International',    'tickers': 'EFA, EEM, VEA, VWO, IEFA, ACWI, EWJ, FXI',         'group': 'ETFs'},
    {'label': 'Bonds',            'tickers': 'TLT, IEF, SHY, BND, AGG, HYG, LQD',               'group': 'ETFs'},
    {'label': 'Commodities',      'tickers': 'GLD, SLV, USO, UNG, PDBC, DBC, CORN',              'group': 'ETFs'},
    {'label': 'Volatility',       'tickers': 'UVXY, SVXY, VXX',                                  'group': 'ETFs'},
    # --- Themes ---
    {'label': 'AI & Cloud',       'tickers': 'NVDA, MSFT, GOOGL, AMD, SMCI, ARM, PLTR, AI',      'group': 'Themes', 'recommended': True},
    {'label': 'EV & Clean Energy', 'tickers': 'TSLA, RIVN, NIO, LCID, ENPH, FSLR, NEE, CEG',    'group': 'Themes'},
    {'label': 'Biotech',          'tickers': 'MRNA, BNTX, REGN, VRTX, GILD, BIIB, INCY, SRPT', 'group': 'Themes'},
    {'label': 'Crypto-adjacent',  'tickers': 'COIN, MSTR, RIOT, MARA, CLSK, BTBT',              'group': 'Themes'},
    {'label': 'Defence',          'tickers': 'LMT, RTX, NOC, GD, HII, LDOS, BAH',              'group': 'Themes'},
]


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
    return render(request, 'dashboard/settings.html', {
        'form': form,
        'config': config,
        'watchlist_presets': _WATCHLIST_PRESETS,
    })


# --- HTMX partials -----------------------------------------------------------

@login_required
def query_model(request):
    """
    Run the model on demand for any ticker the user types in.
    Also shows the last 10 signals for that ticker with their outcomes.
    """
    result = None
    ticker = ''
    recent_signals = []

    if request.method == 'POST':
        ticker = request.POST.get('ticker', '').upper().strip()
        if ticker:
            from market.services.alpaca import bars_as_dataframe
            from strategy.agent import load_model, predict
            from strategy.tasks import MIN_BARS_REQUIRED as TASK_MIN, _get_today_sentiment

            df = bars_as_dataframe(ticker)
            if df.empty or len(df) < TASK_MIN:
                result = {
                    'error': f'Not enough bar history for {ticker} ({len(df)} bars, need {TASK_MIN}).',
                }
            else:
                model = load_model()
                prediction = predict(df, model=model)
                sentiment = _get_today_sentiment(ticker)
                result = {
                    'ticker': ticker,
                    'direction': prediction['direction'],
                    'confidence': prediction['confidence'],
                    'sentiment': sentiment,
                    'features': prediction['features'],
                }

            recent_signals = list(
                Signal.objects.filter(symbol=ticker).order_by('-created_at')[:10]
            )

    return render(request, 'dashboard/query.html', {
        'result': result,
        'ticker': ticker,
        'recent_signals': recent_signals,
    })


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


# --- Market Watch ------------------------------------------------------------

# Map Alpaca ticker -> TradingView exchange prefix for common US markets.
_TV_EXCHANGE_MAP = {
    # Most US equities resolve correctly without a prefix.
    # Only add overrides here for ambiguous tickers (e.g. those that clash
    # with futures or forex symbols on TradingView).
}


def _tv_symbol(ticker: str) -> str:
    prefix = _TV_EXCHANGE_MAP.get(ticker.upper())
    if prefix:
        return f'{prefix}:{ticker.upper()}'
    # No prefix — TradingView auto-resolves the exchange for US equities.
    return ticker.upper()


@login_required
def market_watch(request):
    """
    Main market watch page.

    Shows a TradingView chart for the selected symbol plus HTMX-polled
    metrics cards. Defaults to the first symbol in the active watchlist,
    or the first active Symbol in the DB.
    """
    from strategy.risk import get_active_config

    config = get_active_config()
    watchlist = config.watchlist or []
    # Guard against JSONField being stored as a raw string after data migration.
    if isinstance(watchlist, str):
        import json as _json
        try:
            watchlist = _json.loads(watchlist)
        except (ValueError, TypeError):
            watchlist = []

    # Fall back to all active symbols if watchlist is empty.
    if watchlist:
        symbols = watchlist
    else:
        symbols = list(Symbol.objects.filter(active=True).values_list('ticker', flat=True).order_by('ticker'))

    selected = request.GET.get('symbol', symbols[0] if symbols else '').upper()
    if selected not in symbols and symbols:
        selected = symbols[0]

    context = {
        'symbols': symbols,
        'selected': selected,
        'tv_symbol': _tv_symbol(selected) if selected else '',
    }
    return render(request, 'dashboard/market.html', context)


@login_required
def htmx_stock_snapshot(request, symbol):
    """HTMX partial — returns refreshed metrics cards for *symbol*."""
    snapshot = get_stock_snapshot(symbol.upper())
    return render(request, 'dashboard/partials/stock_snapshot.html', {
        'symbol': symbol.upper(),
        'snap': snapshot,
    })
