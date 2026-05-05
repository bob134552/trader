import collections
import json

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import HttpResponse
from django.shortcuts import redirect, render
from django_htmx.http import trigger_client_event

from market.models import NewsArticle, Symbol
from market.services.alpaca import get_stock_snapshot
from orders.models import Order, PortfolioSnapshot, Position
from strategy.models import BacktestRun, Signal
from strategy.risk import get_active_config

from .forms import StrategyConfigForm


def _model_info() -> dict:
    """
    Read the latest model sidecar JSON and return a display-ready dict.
    Returns an empty dict if no model or sidecar exists.
    """
    try:
        from strategy.agent import _get_latest_model_path, _sidecar_path
        model_path = _get_latest_model_path()
        if not model_path:
            return {}
        info = {'filename': model_path.name}
        sidecar = _sidecar_path(model_path)
        if sidecar.exists():
            data = json.loads(sidecar.read_text())
            info['val_loss'] = data.get('val_loss')
            info['trained_at'] = data.get('trained_at', '')
            info['num_rounds'] = data.get('num_rounds')
            info['num_bars'] = data.get('num_bars')
        return info
    except Exception:
        return {}


def _performance_stats() -> dict:
    """
    Compute win/loss stats from Signal records that have confirmed outcomes.
    Includes profit factor and avg win/loss for a more complete picture.
    """
    qs = Signal.objects.filter(
        acted_on=True,
        outcome__isnull=False,
        entry_price__isnull=False,
        exit_price__isnull=False,
    )
    total = qs.count()
    wins_qs = qs.filter(outcome=Signal.WIN)
    losses_qs = qs.filter(outcome=Signal.LOSS)
    wins = wins_qs.count()
    losses = losses_qs.count()
    acted_total = Signal.objects.filter(acted_on=True).count()

    # Compute per-trade P&L amounts.
    win_amounts = []
    loss_amounts = []
    for row in qs.values('direction', 'entry_price', 'exit_price', 'outcome'):
        raw = float(row['exit_price']) - float(row['entry_price'])
        pnl = -raw if row['direction'] == Signal.SHORT else raw
        if row['outcome'] == Signal.WIN:
            win_amounts.append(abs(pnl))
        else:
            loss_amounts.append(abs(pnl))

    avg_win = round(sum(win_amounts) / len(win_amounts), 2) if win_amounts else None
    avg_loss = round(sum(loss_amounts) / len(loss_amounts), 2) if loss_amounts else None
    total_win = sum(win_amounts)
    total_loss = sum(loss_amounts)
    profit_factor = round(total_win / total_loss, 2) if total_loss > 0 else None

    return {
        'wins': wins,
        'losses': losses,
        'total_outcomes': total,
        'acted_total': acted_total,
        'win_rate': round(wins / total * 100, 1) if total > 0 else None,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'profit_factor': profit_factor,
        'total_pnl': round(total_win - total_loss, 2),
    }


def _pnl_by_symbol() -> str:
    """
    Return a JSON-serialisable list of {symbol, pnl} dicts sorted by pnl desc.
    Only includes signals with entry_price and exit_price set.
    """
    qs = Signal.objects.filter(
        acted_on=True,
        outcome__isnull=False,
        entry_price__isnull=False,
        exit_price__isnull=False,
    ).values('symbol', 'direction', 'entry_price', 'exit_price')

    pnl_map: dict[str, float] = collections.defaultdict(float)
    for row in qs:
        pnl = float(row['exit_price']) - float(row['entry_price'])
        if row['direction'] == Signal.SHORT:
            pnl = -pnl
        pnl_map[row['symbol']] += pnl

    data = sorted(
        [{'symbol': s, 'pnl': round(p, 2)} for s, p in pnl_map.items()],
        key=lambda x: x['pnl'],
        reverse=True,
    )
    return json.dumps(data)


@login_required
def home(request):
    import datetime
    from market.models import MarketRegime

    snapshot = PortfolioSnapshot.objects.first()
    ticker_filter = request.GET.get('ticker', '').upper().strip()
    articles_qs = NewsArticle.objects.all()
    if ticker_filter:
        articles_qs = articles_qs.filter(tickers__contains=ticker_filter)

    regime_obj = MarketRegime.objects.filter(date=datetime.date.today()).first()
    current_regime = regime_obj.regime if regime_obj else None
    vix_close = regime_obj.vix_close if regime_obj else None

    context = {
        'snapshot': snapshot,
        'ticker_filter': ticker_filter,
        'articles': list(articles_qs[:100]),
        'model_info': _model_info(),
        'performance_stats': _performance_stats(),
        'pnl_by_symbol_json': _pnl_by_symbol(),
        'current_regime': current_regime,
        'vix_close': vix_close,
    }
    return render(request, 'dashboard/home.html', context)


@login_required
def positions(request):
    from django.db.models import Sum
    positions_qs = Position.objects.all().order_by('symbol')
    total_pnl = positions_qs.aggregate(t=Sum('unrealized_pnl'))['t'] or 0
    context = {'positions': positions_qs, 'total_pnl': total_pnl}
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
    {'label': 'Penny Stocks',     'tickers': 'SNDL, MMAT, NKLA, CLOV, BBIG, SPCE, GNUS, IDEX', 'group': 'Themes'},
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


@login_required
def backtests(request):
    runs = BacktestRun.objects.all()[:20]
    return render(request, 'dashboard/backtests.html', {'runs': runs})


@login_required
def query_model(request):
    """
    Ad-hoc model prediction: user enters a ticker and gets back the current
    direction, confidence, sentiment, and indicator snapshot.
    """
    result = None
    ticker = ''
    recent_signals = []

    if request.method == 'POST':
        ticker = request.POST.get('ticker', '').upper().strip()
        if ticker:
            try:
                from market.services.alpaca import bars_as_dataframe
                from strategy.agent import load_model, predict

                df = bars_as_dataframe(ticker)
                if df is None or df.empty or len(df) < 60:
                    result = {'error': f'Not enough bars for {ticker}.'}
                else:
                    model = load_model()
                    pred = predict(df, model=model)
                    sentiment = None
                    try:
                        from strategy.tasks import _get_today_sentiment
                        sentiment = _get_today_sentiment(ticker)
                    except Exception:
                        pass
                    result = {
                        'ticker': ticker,
                        'direction': pred['direction'],
                        'confidence': pred['confidence'],
                        'features': pred['features'],
                        'sentiment': sentiment,
                    }
            except Exception as exc:
                result = {'error': str(exc)}

        recent_signals = (
            Signal.objects.filter(symbol=ticker)
            .order_by('-created_at')[:10]
        )

    return render(request, 'dashboard/query.html', {
        'ticker': ticker,
        'result': result,
        'recent_signals': recent_signals,
    })


# --- HTMX partials -----------------------------------------------------------

@login_required
def news(request):
    ticker_filter = request.GET.get('ticker', '').upper().strip()
    qs = NewsArticle.objects.all()
    if ticker_filter:
        qs = qs.filter(tickers__contains=ticker_filter)
    articles = list(qs[:100])
    return render(request, 'dashboard/news.html', {
        'articles': articles,
        'ticker_filter': ticker_filter,
    })


@login_required
def htmx_portfolio_stats(request):
    snapshot = PortfolioSnapshot.objects.first()
    return render(
        request,
        'dashboard/partials/portfolio_stats.html',
        {'snapshot': snapshot, 'performance_stats': _performance_stats()},
    )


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
    from django.db.models import Sum
    positions_qs = Position.objects.all().order_by('symbol')
    total_pnl = positions_qs.aggregate(t=Sum('unrealized_pnl'))['t'] or 0
    has_profitable = positions_qs.filter(unrealized_pnl__gt=0).exists()
    return render(request, 'dashboard/partials/positions_table.html', {
        'positions': positions_qs,
        'total_pnl': total_pnl,
        'has_profitable': has_profitable,
    })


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


@login_required
def close_all_profitable(request):
    if request.method != 'POST':
        return HttpResponse(status=405)

    import os
    from alpaca.trading import TradingClient
    api_key = os.environ.get('ALPACA_API_KEY', '')
    secret_key = os.environ.get('ALPACA_SECRET_KEY', '')
    paper = os.environ.get('ALPACA_PAPER', 'True').lower() == 'true'

    profitable = Position.objects.filter(unrealized_pnl__gt=0)
    if not profitable.exists():
        if request.htmx:
            response = HttpResponse()
            trigger_client_event(response, 'positionsClosed', {})
            return response
        return redirect('dashboard:positions')

    client = TradingClient(api_key, secret_key, paper=paper)
    closed, failed = [], []
    for pos in profitable:
        try:
            client.close_position(pos.symbol)
            closed.append(pos.symbol)
        except Exception as exc:
            failed.append(f'{pos.symbol} ({exc})')

    if closed:
        messages.success(request, f'Closed profitable positions: {", ".join(closed)}.')
    if failed:
        messages.error(request, f'Failed to close: {", ".join(failed)}.')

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
        symbols = sorted(watchlist)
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
