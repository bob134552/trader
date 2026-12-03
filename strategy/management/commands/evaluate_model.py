"""
Management command: evaluate_model

Scores model variants out of sample with a purged walk-forward split by date,
against a no-skill baseline and buy-and-hold. See strategy/evaluation.py.

Usage:
    python manage.py evaluate_model
    python manage.py evaluate_model --symbols AAPL MSFT --start 2015-01-01 --folds 5
"""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf
from django.conf import settings
from django.core.management.base import BaseCommand

from strategy import evaluation as ev

DEFAULT_SYMBOLS = ['AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'META', 'JPM', 'XOM', 'JNJ', 'PG']


def _download(ticker, start, end, cache_dir: Path) -> pd.DataFrame:
    path = cache_dir / f'{ticker}_{start}_{end}.csv'
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    if getattr(df.index, 'tz', None) is not None:
        df.index = df.index.tz_localize(None)
    df = df[['open', 'high', 'low', 'close', 'volume']].astype(float)
    df.to_csv(path)
    return df


class Command(BaseCommand):
    help = 'Out-of-sample evaluation of signal model variants (purged walk-forward).'

    def add_arguments(self, parser):
        parser.add_argument('--symbols', nargs='+', default=DEFAULT_SYMBOLS)
        parser.add_argument('--start', default='2014-01-01')
        parser.add_argument('--end', default='2025-12-31')
        parser.add_argument('--folds', type=int, default=5)
        parser.add_argument('--embargo', type=int, default=5, help='Trading days purged before each test block')
        parser.add_argument('--variants', nargs='+', default=list(ev.VARIANTS))
        parser.add_argument('--cost-pct', type=float, default=0.10)
        parser.add_argument('--max-position-pct', type=float, default=10.0)
        parser.add_argument('--holdout-start', default='2025-01-01',
                            help='Dates from here on are kept out of the folds and scored once at the end '
                                 '("none" to disable)')
        parser.add_argument('--exclude', nargs='*', default=[],
                            help='Symbols to drop, e.g. NVDA, to check one name is not carrying the result')

    def handle(self, *args, **o):
        cache = Path(settings.BASE_DIR) / 'data_cache'
        cache.mkdir(exist_ok=True)
        start, end = o['start'], o['end']

        wanted = [x for x in o["symbols"] if x not in o["exclude"]]
        self.stdout.write(f"Downloading {len(wanted)} symbols + SPY, {start} to {end}...")
        spy = _download('SPY', start, end, cache)
        if spy.empty:
            self.stderr.write('SPY download failed. Aborting.')
            return
        bars = {}
        for s in wanted:
            df = _download(s, start, end, cache)
            if df.empty:
                self.stdout.write(self.style.WARNING(f'  {s}: no data, skipped'))
                continue
            bars[s] = df

        panel = ev.build_panel(bars, spy)
        closes = pd.DataFrame({s: df['close'] for s, df in bars.items()})
        closes['SPY'] = spy['close']

        split = ev.row_order_split_report(panel)
        self.stdout.write(self.style.WARNING(
            '\nCurrent agent.train() "time-based" validation slice: '
            f'symbols {split["val_symbols"]}, dates {split["val_date_min"]} to '
            f'{split["val_date_max"]} (train runs to {split["train_date_max"]}).'
        ))

        report = {'args': {k: v for k, v in o.items() if k in (
            'symbols', 'start', 'end', 'folds', 'embargo', 'variants', 'cost_pct', 'max_position_pct',
            'holdout_start', 'exclude')},
            'row_order_split': split, 'variants': {}}

        holdout = None if str(o['holdout_start']).lower() == 'none' else o['holdout_start']
        for name in o['variants']:
            cfg = ev.VARIANTS[name]
            full = cfg.get('full_invest', False)
            self.stdout.write(self.style.SUCCESS(f'\n=== {name} ==='))
            res = ev.evaluate_variant(panel, name, n_folds=o['folds'], embargo=o['embargo'],
                                      holdout_start=holdout)
            summ = ev.summarize(res['folds'])
            eq = ev.simulate_long_only(res['predictions'], cost_pct=o['cost_pct'],
                                       max_position_pct=o['max_position_pct'], full_invest=full)
            portfolio = {'strategy': ev.perf_stats(eq), **ev.benchmarks(closes, eq.index)}
            ew = ev.equal_weight_daily(closes, eq.index)
            alpha = ev.alpha_regression(eq, pd.DataFrame({'SPY': closes['SPY'], 'EW': ew}))

            # Per fold: did the strategy beat equal-weight buy-and-hold?
            for f in res['folds']:
                d = eq.loc[f['test_start']:f['test_end']].index
                f['cagr_pct'] = ev.perf_stats(eq.loc[d])['cagr_pct']
                f['ew_bh_cagr_pct'] = ev.benchmarks(closes, d)['symbols_buy_hold']['cagr_pct']
            beat_ew = sum(f['cagr_pct'] > f['ew_bh_cagr_pct'] for f in res['folds'])

            self.stdout.write(f'{"fold":<5}{"test dates":<25}{"skill%":>8}{"AUC":>7}{"IC":>7}'
                              f'{"cov%":>7}{"hit%":>7}{"base%":>7}{"bps":>7}{"CAGR":>8}{"EW":>8}')
            for f in res['folds']:
                self.stdout.write(
                    f'{f["fold"]:<5}{f["test_start"] + ".." + f["test_end"]:<25}'
                    f'{f["skill_pct"]:>8.2f}{f["auc_up_edge"]:>7.3f}{f.get("ic_mean", float("nan")):>7.3f}'
                    f'{f["long_coverage_pct"]:>7.1f}{f["long_hit_rate_pct"]:>7.1f}{f["base_up_rate_pct"]:>7.1f}'
                    f'{f["long_mean_bps"]:>7.1f}{f["cagr_pct"]:>8.1f}{f["ew_bh_cagr_pct"]:>8.1f}')
            ic_line = ''
            if 'ic_mean' in res['folds'][0]:
                ics = [f['ic_mean'] for f in res['folds']]
                ts = [f['ic_t'] for f in res['folds']]
                pooled_t = sum(ts) / len(ts) ** 0.5  # Stouffer: folds are disjoint
                summ['ic_t_pooled'] = pooled_t
                ic_line = (f', rank IC {sum(ics) / len(ics):.4f}, pooled t {pooled_t:.2f} '
                           f'(fold t {", ".join(f"{t:.1f}" for t in ts)})')
            self.stdout.write(
                f'Pooled: skill {summ["skill_pct"]:+.2f}% vs prior, AUC {summ["auc_up_edge"]:.3f}'
                f'{ic_line}, LONG hit {summ["long_hit_rate_pct"]:.1f}% vs base {summ["base_up_rate_pct"]:.1f}%')
            for k, st in portfolio.items():
                self.stdout.write(f'  {k:<18} CAGR {st["cagr_pct"]:>6.2f}%  Sharpe {st["sharpe"]:>5.2f}  '
                                  f'MaxDD {st["max_drawdown_pct"]:>7.2f}%')
            gap = portfolio['strategy']['cagr_pct'] - portfolio['spy_buy_hold']['cagr_pct']
            self.stdout.write(f'  CAGR vs SPY: {gap:+.2f} pts/yr; beat EW buy-hold in {beat_ew}/{len(res["folds"])} folds')
            if alpha:
                self.stdout.write(f'  Alpha vs SPY+EW: {alpha["alpha_ann_pct"]:+.2f}%/yr (t {alpha["alpha_t"]:.2f}), '
                                  f'beta SPY {alpha["beta_SPY"]:.2f}, beta EW {alpha["beta_EW"]:.2f}')

            entry = {'summary': summ, 'folds': res['folds'], 'portfolio': portfolio,
                     'cagr_vs_spy': gap, 'beat_ew_folds': beat_ew, 'alpha': alpha}
            if holdout:
                h = ev.evaluate_holdout(panel, name, holdout, embargo=o['embargo'])
                if h:
                    heq = ev.simulate_long_only(h['predictions'], cost_pct=o['cost_pct'],
                                                max_position_pct=o['max_position_pct'], full_invest=full)
                    hp = {'strategy': ev.perf_stats(heq), **ev.benchmarks(closes, heq.index)}
                    hrow = h['row']
                    self.stdout.write(self.style.WARNING(
                        f'  HOLDOUT {hrow["test_start"]}..{hrow["test_end"]}: AUC {hrow["auc_up_edge"]:.3f}'
                        + (f', IC {hrow["ic_mean"]:.4f} (t {hrow["ic_t"]:.1f})' if 'ic_mean' in hrow else '')
                        + f', CAGR {hp["strategy"]["cagr_pct"]:.1f}% vs SPY {hp["spy_buy_hold"]["cagr_pct"]:.1f}%'
                        f' vs EW {hp["symbols_buy_hold"]["cagr_pct"]:.1f}%'))
                    entry['holdout'] = {'row': hrow, 'portfolio': hp}
            report['variants'][name] = entry

        out_dir = Path(settings.BASE_DIR) / 'reports'
        out_dir.mkdir(exist_ok=True)
        out = out_dir / f'eval_{datetime.now():%Y%m%d_%H%M%S}.json'
        out.write_text(json.dumps(report, indent=2, default=str))
        self.stdout.write(self.style.SUCCESS(f'\nReport: {out}'))
