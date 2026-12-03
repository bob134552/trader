import collections
import json
from decimal import Decimal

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


def _closed_trades() -> list[dict]:
    """
    Closed, acted-on signals with their dollar P&L.

    P&L = (exit - entry) x shares, sign-flipped for SHORT. Shares come from the
    signal's filled entry orders (buy for LONG, sell for SHORT). Older signals
    with no linked fill fall back to 1 share, so they still count toward
    win/loss but add only a per-share amount to the dollar totals.
    """
    from django.db.models import Q, Sum

    qs = (
        Signal.objects
        .filter(
            acted_on=True,
            outcome__isnull=False,
            entry_price__isnull=False,
            exit_price__isnull=False,
        )
        .annotate(
            long_qty=Sum('orders__qty', filter=Q(orders__side=Order.BUY, orders__status=Order.FILLED)),
            short_qty=Sum('orders__qty', filter=Q(orders__side=Order.SELL, orders__status=Order.FILLED)),
        )
        .values('symbol', 'direction', 'entry_price', 'exit_price', 'outcome', 'long_qty', 'short_qty')
    )
    trades = []
    for row in qs:
        is_short = row['direction'] == Signal.SHORT
        qty = row['short_qty'] if is_short else row['long_qty']
        qty = float(qty) if qty else 1.0
        per_share = float(row['exit_price']) - float(row['entry_price'])
        if is_short:
            per_share = -per_share
        trades.append({
            'symbol': row['symbol'],
            'outcome': row['outcome'],
            'pnl': per_share * qty,
        })
    return trades


def _performance_stats() -> dict:
    """
    Win/loss stats from closed trades, in dollars (price move x shares).
    Includes profit factor and avg win/loss for a more complete picture.
    """
    trades = _closed_trades()
    total = len(trades)
    win_amounts = [abs(t['pnl']) for t in trades if t['outcome'] == Signal.WIN]
    loss_amounts = [abs(t['pnl']) for t in trades if t['outcome'] != Signal.WIN]
    wins = len(win_amounts)
    losses = len(loss_amounts)
    acted_total = Signal.objects.filter(acted_on=True).count()

    avg_win = round(sum(win_amounts) / wins, 2) if wins else None
    avg_loss = round(sum(loss_amounts) / losses, 2) if losses else None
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
    Return a JSON list of {symbol, pnl} dicts (dollars) sorted by pnl desc.
    """
    pnl_map: dict[str, float] = collections.defaultdict(float)
    for trade in _closed_trades():
        pnl_map[trade['symbol']] += trade['pnl']

    data = sorted(
        [{'symbol': s, 'pnl': round(p, 2)} for s, p in pnl_map.items()],
        key=lambda x: x['pnl'],
        reverse=True,
    )
    return json.dumps(data)


def _equity_series() -> list[dict]:
    """Daily equity (last snapshot of each day), oldest first, for charts."""
    by_day = {}
    rows = PortfolioSnapshot.objects.order_by('created_at').values_list('created_at', 'equity')
    for created_at, equity in rows.iterator():
        by_day[created_at.date().isoformat()] = float(equity)
    return [{'time': t, 'value': v} for t, v in sorted(by_day.items())]


def _benchmark_series(ticker: str, start: str | None) -> list[dict]:
    """Daily closes for a benchmark ticker from stored bars, from `start` on."""
    from market.models import Bar

    if not start:
        return []
    qs = (
        Bar.objects
        .filter(symbol__ticker=ticker, timeframe=Bar.TIMEFRAME_1D, timestamp__date__gte=start)
        .order_by('timestamp')
        .values_list('timestamp', 'close')
    )
    by_day = {ts.date().isoformat(): float(close) for ts, close in qs}
    return [{'time': t, 'value': v} for t, v in sorted(by_day.items())]


def _equity_chart_data() -> dict:
    """Equity and SPY daily series for the overview chart."""
    equity = _equity_series()
    spy = _benchmark_series('SPY', equity[0]['time'] if equity else None)
    return {'equity': equity, 'spy': spy}


def _sparkline_points(values: list[float], width: int = 160, height: int = 28) -> str:
    """SVG polyline points for a small trend line."""
    if len(values) < 2:
        return ''
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    step = (width - 4) / (len(values) - 1)
    return ' '.join(
        f'{2 + i * step:.1f},{2 + (height - 4) * (1 - (v - lo) / span):.1f}'
        for i, v in enumerate(values)
    )


def _kpis() -> dict:
    """Headline numbers for the KPI strip at the top of the overview."""
    snapshot = PortfolioSnapshot.objects.first()
    if snapshot is None:
        return {'snapshot': None}
    equity = float(snapshot.equity)
    series = [p['value'] for p in _equity_series()]
    recent = series[-30:]
    change_pct = None
    if len(recent) >= 2 and recent[0]:
        change_pct = (recent[-1] / recent[0] - 1) * 100
    invested = sum(abs(float(p.qty) * float(p.current_price)) for p in Position.objects.all())
    prev_equity = equity - float(snapshot.daily_pnl)
    return {
        'snapshot': snapshot,
        'change_pct': change_pct,
        'change_days': len(recent),
        'sparkline': _sparkline_points(recent),
        'daily_pnl_pct': (float(snapshot.daily_pnl) / prev_equity * 100) if prev_equity else None,
        'invested_pct': (invested / equity * 100) if equity else None,
        'position_count': Position.objects.count(),
    }


def _attention_items(positions: list, model_health: dict) -> list[dict]:
    """
    Things that need a look, worst first. Each item:
    {'level': 'bad'|'warn'|'ok', 'title', 'detail', 'url'}.
    """
    import collections as _c
    import datetime

    from django.urls import reverse
    from django.utils import timezone

    config = get_active_config()
    items = []

    if not config.enabled:
        items.append({'level': 'bad', 'title': 'Trading is halted',
                      'detail': 'No new signals or orders until you resume.', 'url': ''})
    elif config.trading_halted:
        items.append({'level': 'bad', 'title': 'Daily loss cap hit',
                      'detail': f'Paused at -{config.daily_loss_cap_pct}% today. Resets next session.',
                      'url': ''})
    elif not config.auto_trade:
        items.append({'level': 'warn', 'title': 'Auto-trade is off',
                      'detail': 'Signals are logged but no orders are placed.',
                      'url': reverse('dashboard:settings')})

    if model_health['status'] == 'fail':
        auc = model_health.get('auc')
        detail = f"Out-of-sample AUC {auc:.2f}, " if auc is not None else ''
        detail += f"beat equal-weight in {model_health['beat_ew_folds']}/{model_health['n_folds']} folds"
        items.append({'level': 'bad', 'title': 'Model has no proven edge',
                      'detail': f"{detail} (evaluate_model, {model_health['report_date']}).",
                      'url': reverse('dashboard:backtests')})
    elif model_health['status'] == 'missing':
        items.append({'level': 'warn', 'title': 'Model not evaluated',
                      'detail': 'Run python manage.py evaluate_model to check it out of sample.',
                      'url': ''})

    stop = float(config.stop_loss_pct or 0)
    if stop:
        near = [p for p in positions if p.pnl_pct is not None and float(p.pnl_pct) <= -0.75 * stop]
        if near:
            names = ', '.join(f'{p.symbol} {float(p.pnl_pct):+.1f}%' for p in near[:3])
            items.append({'level': 'warn', 'title': f'{len(near)} position{"s" if len(near) != 1 else ""} near stop loss',
                          'detail': f'{names} · stop {stop:g}%', 'url': reverse('dashboard:positions')})

    today = timezone.localdate()
    blocked = list(
        Signal.objects.filter(created_at__date=today, acted_on=False)
        .exclude(blocked_reason='').values_list('blocked_reason', flat=True)
    )
    if blocked:
        reason, _ = _c.Counter(blocked).most_common(1)[0]
        items.append({'level': 'warn', 'title': f'{len(blocked)} signal{"s" if len(blocked) != 1 else ""} blocked today',
                      'detail': f'Most often: {reason}', 'url': reverse('dashboard:signals')})

    last = PortfolioSnapshot.objects.first()
    if last is None:
        items.append({'level': 'warn', 'title': 'No portfolio data yet',
                      'detail': 'Start the scheduler or sync positions.', 'url': ''})
    elif timezone.now() - last.created_at > datetime.timedelta(days=3):
        items.append({'level': 'warn', 'title': 'Portfolio data is stale',
                      'detail': f'Last sync {last.created_at:%b %d %H:%M}. Is the scheduler running?', 'url': ''})
    else:
        items.append({'level': 'ok', 'title': 'Data is fresh',
                      'detail': f'Last portfolio sync {last.created_at:%b %d %H:%M}.', 'url': ''})

    order = {'bad': 0, 'warn': 1, 'ok': 2}
    return sorted(items, key=lambda it: order[it['level']])


def _pnl_bars() -> list[dict]:
    """Realised P&L by symbol, with bar widths as % of half the track."""
    rows = json.loads(_pnl_by_symbol())
    top = max((abs(r['pnl']) for r in rows), default=0) or 1
    return [{**r, 'width': abs(r['pnl']) / top * 50} for r in rows[:12]]


def _holdings_news(symbols: list[str], limit: int = 6) -> list:
    """Latest articles that mention a held symbol, else the latest overall."""
    recent = list(NewsArticle.objects.all()[:200])
    held = set(symbols)
    matched = [a for a in recent if held.intersection(a.tickers or [])]
    return (matched or recent)[:limit]


@login_required
def home(request):
    import datetime

    from market.models import MarketRegime

    from .model_health import live_model_health

    positions = _positions_context()['positions']
    model_health = live_model_health()
    regime_obj = MarketRegime.objects.filter(date=datetime.date.today()).first()

    context = {
        **_kpis(),
        'chart_data': _equity_chart_data(),
        'attention': _attention_items(positions, model_health),
        'performance_stats': _performance_stats(),
        'pnl_bars': _pnl_bars(),
        'news': _holdings_news([p.symbol for p in positions]),
        'holding_symbols': [p.symbol for p in positions],
        'model_info': _model_info(),
        'model_health': model_health,
        'current_regime': regime_obj.regime if regime_obj else None,
        'vix_close': regime_obj.vix_close if regime_obj else None,
    }
    return render(request, 'dashboard/home.html', context)


@login_required
def news(request):
    ticker_filter = request.GET.get('ticker', '').upper().strip()
    articles = list(NewsArticle.objects.all()[:300])
    if ticker_filter:
        articles = [a for a in articles if ticker_filter in (a.tickers or [])]
    return render(request, 'dashboard/news.html', {
        'articles': articles[:100],
        'ticker_filter': ticker_filter,
    })


def _positions_context() -> dict:
    """
    Open positions plus totals for the positions table.

    Each position gets ``pnl_pct`` (unrealised P&L as a % of cost basis,
    |qty| x avg entry, so shorts work too), ``market_value``, ``weight_pct``
    (% of latest equity) and ``weight_bar`` (weight as % of the per-position
    cap, for the bar).
    """
    snapshot = PortfolioSnapshot.objects.first()
    equity = snapshot.equity if snapshot else None
    cap = Decimal(str(get_active_config().max_position_pct))
    positions = list(Position.objects.all().order_by('symbol'))
    for pos in positions:
        cost_basis = abs(pos.qty * pos.avg_entry_price)
        pos.pnl_pct = (pos.unrealized_pnl / cost_basis * 100) if cost_basis else None
        pos.market_value = abs(pos.qty * pos.current_price)
        pos.weight_pct = (pos.market_value / equity * 100) if equity else None
        pos.weight_bar = min(pos.weight_pct / cap * 100, 100) if (pos.weight_pct is not None and cap) else 0
    return {
        'positions': positions,
        'total_pnl': sum((p.unrealized_pnl for p in positions), 0),
        'market_value': sum((p.market_value for p in positions), 0),
        'has_profitable': any(p.unrealized_pnl > 0 for p in positions),
        'max_position_pct': cap,
    }


@login_required
def positions(request):
    return render(request, 'dashboard/positions.html', _positions_context())


PAGE_SIZE = 50


def _page(request, qs):
    """Paginate a queryset with ?page=, PAGE_SIZE rows a page."""
    from django.core.paginator import Paginator
    return Paginator(qs, PAGE_SIZE).get_page(request.GET.get('page'))


def _symbol_query(request) -> str:
    return request.GET.get('q', '').upper().strip()


@login_required
def orders(request):
    status_filter = request.GET.get('status', '')
    q = _symbol_query(request)
    qs = Order.objects.select_related('signal').order_by('-created_at')
    if status_filter:
        qs = qs.filter(status=status_filter)
    if q:
        qs = qs.filter(symbol__startswith=q)
    page = _page(request, qs)
    context = {
        'orders': page.object_list,
        'page': page,
        'q': q,
        'status_filter': status_filter,
        'status_choices': Order.STATUS_CHOICES,
    }
    return render(request, 'dashboard/orders.html', context)


@login_required
def signals(request):
    direction_filter = request.GET.get('direction', '')
    q = _symbol_query(request)
    qs = Signal.objects.order_by('-created_at')
    if direction_filter:
        qs = qs.filter(direction=direction_filter)
    if q:
        qs = qs.filter(symbol__startswith=q)
    page = _page(request, qs)
    context = {
        'signals': page.object_list,
        'page': page,
        'q': q,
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
def toggle_trading(request):
    """
    Kill switch from the top bar: flip StrategyConfig.enabled.

    Halting stops new signals and orders. Open positions stay open.
    """
    if request.method != 'POST':
        return HttpResponse(status=405)

    from django.utils.http import url_has_allowed_host_and_scheme

    config = get_active_config()
    config.enabled = not config.enabled
    config.save(update_fields=['enabled', 'updated_at'])
    if config.enabled:
        messages.success(request, 'Trading resumed. New signals will be generated on the next run.')
    else:
        messages.success(request, 'Trading halted. No new signals or orders. Open positions are unchanged.')

    next_url = request.POST.get('next', '')
    if not url_has_allowed_host_and_scheme(
        next_url, allowed_hosts={request.get_host()}, require_https=request.is_secure(),
    ):
        next_url = 'dashboard:home'
    return redirect(next_url)


def _run_summary(run) -> dict:
    """Display fields for one BacktestRun: benchmark rows, curve, metrics."""
    m = run.metrics_json or {}
    comparison = m.get('comparison') or {}
    labels = {'strategy': 'Strategy', 'spy_buy_hold': 'SPY buy & hold',
              'symbols_buy_hold': 'Same symbols, equal-weight buy & hold'}
    rows = [
        {'key': k, 'label': labels.get(k, k), **v}
        for k, v in comparison.items() if isinstance(v, dict)
    ]
    strat = comparison.get('strategy') or {}
    verdicts = []
    for key in ('spy_buy_hold', 'symbols_buy_hold'):
        bench = comparison.get(key)
        if strat and bench:
            verdicts.append({
                'label': 'vs SPY' if key == 'spy_buy_hold' else 'vs equal-weight',
                'gap': strat.get('cagr_pct', 0) - bench.get('cagr_pct', 0),
            })
    pybroker = m.get('pybroker') or {}
    return {
        'run': run,
        'name': (m.get('strategy') or '').replace('_', ' ').capitalize() or 'Model walk-forward',
        'rows': rows,
        'verdicts': verdicts,
        'vs_spy': next((v['gap'] for v in verdicts if v['label'] == 'vs SPY'), None),
        'curve': m.get('equity_curve') or [],
        'activity': m.get('activity') or {},
        'costs': m.get('costs') or {},
        'params': m.get('params') or {},
        'pybroker': sorted(pybroker.items()),
    }


def _run_forms(bound=None) -> list:
    """The three run forms, unbound except the one just submitted."""
    from .forms import RUN_FORMS
    bound = bound or {}
    return [bound.get(kind) or form_cls(prefix=kind) for kind, form_cls in RUN_FORMS.items()]


def _jobs_context(request) -> dict:
    from .jobs import mark_orphans
    from .models import Job
    mark_orphans()
    jobs = list(Job.objects.all()[:6])
    return {
        'jobs': jobs,
        'jobs_active': any(j.is_active for j in jobs),
        'active_kinds': {j.kind for j in jobs if j.is_active},
    }


@login_required
def backtests(request):
    from .model_health import evaluation_summary
    runs = [_run_summary(r) for r in BacktestRun.objects.all()[:30]]
    jobs_ctx = _jobs_context(request)
    return render(request, 'dashboard/backtests.html', {
        'runs': runs,
        'evaluation': evaluation_summary(),
        'run_forms': _run_forms(),
        'can_run': request.user.is_staff,
        **jobs_ctx,
    })


@login_required
def run_job(request, kind):
    """
    Start evaluate_model / run_sma_backtest / run_backtest in the background.
    Staff only. None of these commands place orders.
    """
    from .forms import RUN_FORMS
    from .jobs import JobBusy, submit

    if request.method != 'POST':
        return HttpResponse(status=405)
    if not request.user.is_staff:
        return HttpResponse('Only staff accounts can start runs.', status=403)
    form_cls = RUN_FORMS.get(kind)
    if form_cls is None:
        return HttpResponse(status=404)

    form = form_cls(request.POST, prefix=kind)
    status_msg = ''
    if form.is_valid():
        try:
            job = submit(kind, form.to_args(), request.user)
            status_msg = f'{job.get_kind_display()} started.'
        except JobBusy as exc:
            form.add_error(None, f'{exc} Wait for it to finish.')

    if not request.htmx:
        if status_msg:
            messages.success(request, status_msg)
        else:
            messages.error(request, ' '.join(form.non_field_errors()) or 'Check the run options.')
        return redirect('dashboard:backtests')

    response = render(request, 'dashboard/partials/run_forms.html', {
        'run_forms': _run_forms({kind: form}),
        'can_run': True,
        'status_msg': status_msg,
        'status_kind': kind,
    })
    return trigger_client_event(response, 'jobs-changed')


@login_required
def htmx_jobs(request):
    """Recent runs. Tells the page to refresh its results once a watched run ends."""
    from .models import Job
    ctx = _jobs_context(request)
    response = render(request, 'dashboard/partials/jobs_list.html', ctx)
    watched = [int(x) for x in request.GET.get('watch', '').split(',') if x.isdigit()]
    if watched and Job.objects.filter(pk__in=watched).exclude(status__in=Job.ACTIVE).exists():
        trigger_client_event(response, 'jobs-finished')
    return response


@login_required
def backtest_detail(request, run_id):
    from django.shortcuts import get_object_or_404
    run = get_object_or_404(BacktestRun, run_id=run_id)
    return render(request, 'dashboard/backtest_detail.html', _run_summary(run))


def _predict_symbol(ticker: str) -> dict:
    """Run the live model on stored bars for one ticker (no orders)."""
    try:
        from market.services.alpaca import bars_as_dataframe
        from strategy.agent import load_model, predict

        df = bars_as_dataframe(ticker)
        if df is None or df.empty or len(df) < 60:
            return {'error': f'Not enough daily bars stored for {ticker} (need 60).'}
        pred = predict(df, model=load_model())
        sentiment = None
        try:
            from strategy.tasks import _get_today_sentiment
            sentiment = _get_today_sentiment(ticker)
        except Exception:
            pass
        shap = (pred.get('features') or {}).get('shap_top3') or []
        return {
            'ticker': ticker,
            'direction': pred['direction'],
            'confidence': pred['confidence'],
            'features': {k: v for k, v in (pred.get('features') or {}).items() if k != 'shap_top3'},
            'drivers': shap,
            'sentiment': sentiment,
        }
    except Exception as exc:
        return {'error': str(exc)}


@login_required
def query_model(request):
    """Old /query/ page: send to the Research page for the ticker."""
    ticker = (request.POST.get('ticker') or request.GET.get('ticker') or '').upper().strip()
    if ticker:
        return redirect('dashboard:research_symbol', symbol=ticker)
    return redirect('dashboard:research')


# --- HTMX partials -----------------------------------------------------------

@login_required
def htmx_portfolio_stats(request):
    return render(request, 'dashboard/partials/kpi_strip.html', _kpis())


@login_required
def htmx_equity_chart(request):
    return render(
        request,
        'dashboard/partials/equity_chart.html',
        {'chart_data': _equity_chart_data()},
    )


@login_required
def htmx_status_bar(request):
    # strategy_config and last_sync_at come from the trader_status context processor.
    return render(request, 'dashboard/partials/status_bar.html')


@login_required
def htmx_positions_table(request):
    return render(request, 'dashboard/partials/positions_table.html', _positions_context())


@login_required
def close_position(request, symbol):
    if request.method != 'POST':
        return HttpResponse(status=405)

    import os
    from alpaca.trading import TradingClient
    api_key = os.environ.get('ALPACA_API_KEY', '')
    secret_key = os.environ.get('ALPACA_SECRET_KEY', '')

    try:
        client = TradingClient(api_key, secret_key, paper=True)  # paper only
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

    profitable = Position.objects.filter(unrealized_pnl__gt=0)
    if not profitable.exists():
        if request.htmx:
            response = HttpResponse()
            trigger_client_event(response, 'positionsClosed', {})
            return response
        return redirect('dashboard:positions')

    client = TradingClient(api_key, secret_key, paper=True)  # paper only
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


# --- Research ----------------------------------------------------------------

def _universe() -> list[str]:
    """Watchlist symbols, else all active symbols, sorted."""
    watchlist = get_active_config().watchlist or []
    # Guard against JSONField being stored as a raw string after data migration.
    if isinstance(watchlist, str):
        try:
            watchlist = json.loads(watchlist)
        except (ValueError, TypeError):
            watchlist = []
    if watchlist:
        return sorted({str(t).upper() for t in watchlist})
    return list(Symbol.objects.filter(active=True).values_list('ticker', flat=True).order_by('ticker'))


def _price_chart_data(ticker: str, days: int = 730) -> dict:
    """Daily candles from stored bars plus markers for signals that were acted on."""
    import datetime

    from django.utils import timezone

    from market.models import Bar

    since = timezone.now() - datetime.timedelta(days=days)
    bars = (
        Bar.objects
        .filter(symbol__ticker=ticker, timeframe=Bar.TIMEFRAME_1D, timestamp__gte=since)
        .order_by('timestamp')
        .values_list('timestamp', 'open', 'high', 'low', 'close')
    )
    by_day = {}
    for ts, o, h, l, c in bars:
        by_day[ts.date().isoformat()] = {'open': o, 'high': h, 'low': l, 'close': c}
    candles = [{'time': t, **v} for t, v in sorted(by_day.items())]

    markers = []
    if candles:
        acted = (
            Signal.objects
            .filter(symbol=ticker, acted_on=True, created_at__gte=since)
            .exclude(direction=Signal.HOLD)
            .order_by('created_at')
            .values_list('created_at', 'direction', 'confidence')
        )
        for created_at, direction, confidence in acted:
            day = created_at.date().isoformat()
            if day in by_day:
                markers.append({'time': day, 'direction': direction, 'confidence': round(confidence, 1)})
    return {'candles': candles, 'markers': markers}


@login_required
def research(request, symbol=None):
    """
    One page per ticker: price chart with the model's past calls, live
    metrics, model call on demand, your position, recent signals and news.
    """
    symbols = _universe()
    selected = (symbol or request.GET.get('symbol') or (symbols[0] if symbols else '')).upper().strip()
    if not selected:
        return render(request, 'dashboard/research.html', {'symbols': symbols, 'selected': ''})

    position = Position.objects.filter(symbol=selected).first()
    if position is not None:
        cost_basis = abs(position.qty * position.avg_entry_price)
        position.pnl_pct = (position.unrealized_pnl / cost_basis * 100) if cost_basis else None

    news = [a for a in NewsArticle.objects.all()[:300] if selected in (a.tickers or [])][:8]
    context = {
        'symbols': symbols,
        'selected': selected,
        'in_universe': selected in symbols,
        'chart_data': _price_chart_data(selected),
        'position': position,
        'recent_signals': Signal.objects.filter(symbol=selected).order_by('-created_at')[:10],
        'news': news,
        'min_confidence': float(get_active_config().min_confidence),
    }
    return render(request, 'dashboard/research.html', context)


@login_required
def research_predict(request, symbol):
    """HTMX: run the model for one ticker and return the result card."""
    if request.method != 'POST':
        return HttpResponse(status=405)
    from .model_health import live_model_health
    return render(request, 'dashboard/partials/model_call.html', {
        'result': _predict_symbol(symbol.upper()),
        'model_health': live_model_health(),
        'min_confidence': float(get_active_config().min_confidence),
    })


@login_required
def market_watch(request):
    """Old /market/ page: send to the Research page."""
    symbol = request.GET.get('symbol', '').upper().strip()
    if symbol:
        return redirect('dashboard:research_symbol', symbol=symbol)
    return redirect('dashboard:research')


@login_required
def htmx_stock_snapshot(request, symbol):
    """HTMX partial — returns refreshed metrics cards for *symbol*."""
    snapshot = get_stock_snapshot(symbol.upper())
    return render(request, 'dashboard/partials/stock_snapshot.html', {
        'symbol': symbol.upper(),
        'snap': snapshot,
    })
