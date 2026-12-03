"""
Read the latest `python manage.py evaluate_model` report for the dashboard.

The report is the honest, out-of-sample judge of the signal model. The
dashboard shows its verdict next to the signals instead of only val loss.
"""
import json
from pathlib import Path

from django.conf import settings

# The live agent runs the v1 direction model.
LIVE_VARIANT = 'v1'

# Pass bar agreed for promoting a model (see evaluate_model).
MIN_BEAT_EW_SHARE = 0.8   # beat equal-weight buy & hold in >= 4 of 5 folds
MIN_ALPHA_T = 2.0


def _reports_dir() -> Path:
    return Path(settings.BASE_DIR) / 'reports'


def latest_report_path() -> Path | None:
    paths = sorted(_reports_dir().glob('eval_*.json'))
    return paths[-1] if paths else None


def live_model_health() -> dict:
    """
    Summarise the live variant from the newest evaluation report.

    Returns {'status': 'missing'} when no report exists, else a dict with
    status 'pass' or 'fail', the headline numbers, and the report date.
    """
    path = latest_report_path()
    if path is None:
        return {'status': 'missing'}
    try:
        report = json.loads(path.read_text())
        entry = report['variants'][LIVE_VARIANT]
    except (OSError, ValueError, KeyError):
        return {'status': 'missing'}

    folds = entry.get('folds') or []
    n_folds = len(folds)
    beat = entry.get('beat_ew_folds', 0)
    alpha = entry.get('alpha') or {}
    alpha_t = alpha.get('alpha_t')
    auc = (entry.get('summary') or {}).get('auc_up_edge')

    passes = (
        n_folds > 0
        and beat / n_folds >= MIN_BEAT_EW_SHARE
        and alpha_t is not None and alpha_t > MIN_ALPHA_T
    )
    stamp = path.stem.removeprefix('eval_')  # YYYYmmdd_HHMMSS
    return {
        'status': 'pass' if passes else 'fail',
        'auc': auc,
        'beat_ew_folds': beat,
        'n_folds': n_folds,
        'alpha_t': alpha_t,
        'report_date': f'{stamp[0:4]}-{stamp[4:6]}-{stamp[6:8]}' if len(stamp) >= 8 else '',
    }


def evaluation_summary() -> dict | None:
    """
    Every variant in the newest evaluate_model report, with the pass-bar
    checks spelled out for the Backtests page. None when there is no report.
    """
    path = latest_report_path()
    if path is None:
        return None
    try:
        report = json.loads(path.read_text())
        variants = report['variants']
    except (OSError, ValueError, KeyError):
        return None

    rows = []
    for name, entry in variants.items():
        folds = entry.get('folds') or []
        n = len(folds)
        summ = entry.get('summary') or {}
        alpha_t = (entry.get('alpha') or {}).get('alpha_t')
        holdout = ((entry.get('holdout') or {}).get('row') or {})
        ics = [f['ic_mean'] for f in folds if f.get('ic_mean') is not None]
        checks = [
            {'label': f'Beat equal-weight buy & hold in ≥ {MIN_BEAT_EW_SHARE * n:g}/{n} folds',
             'value': f"{entry.get('beat_ew_folds', 0)}/{n}",
             'ok': n > 0 and entry.get('beat_ew_folds', 0) / n >= MIN_BEAT_EW_SHARE},
            {'label': f'Alpha t-stat > {MIN_ALPHA_T:g}',
             'value': f'{alpha_t:.2f}' if alpha_t is not None else '—',
             'ok': alpha_t is not None and alpha_t > MIN_ALPHA_T},
        ]
        if ics:
            pooled_t = summ.get('ic_t_pooled')
            checks.insert(0, {
                'label': 'Rank IC ≥ 0.03 with t > 3',
                'value': f'{sum(ics) / len(ics):.3f}' + (f' · t {pooled_t:.2f}' if pooled_t is not None else ''),
                'ok': sum(ics) / len(ics) >= 0.03 and pooled_t is not None and pooled_t > 3,
            })
        if holdout:
            h_ic = holdout.get('ic_mean')
            h_auc = holdout.get('auc_up_edge')
            checks.append({
                'label': f"Holds on holdout ({holdout.get('test_start', '')[:4]}+)",
                'value': f'IC {h_ic:.3f}' if h_ic is not None else (f'AUC {h_auc:.3f}' if h_auc is not None else '—'),
                'ok': (h_ic > 0) if h_ic is not None else (h_auc is not None and h_auc > 0.52),
            })
        rows.append({
            'name': name,
            'live': name == LIVE_VARIANT,
            'auc': summ.get('auc_up_edge'),
            'checks': checks,
            'passes': all(c['ok'] for c in checks),
            'folds': [
                {'fold': f.get('fold'), 'test_start': f.get('test_start'), 'test_end': f.get('test_end'),
                 'ic': f.get('ic_mean'), 'auc': f.get('auc_up_edge'),
                 'cagr': f.get('cagr_pct'), 'ew': f.get('ew_bh_cagr_pct')}
                for f in folds
            ],
        })
    stamp = path.stem.removeprefix('eval_')
    return {
        'file': path.name,
        'date': f'{stamp[0:4]}-{stamp[4:6]}-{stamp[6:8]}' if len(stamp) >= 8 else '',
        'variants': rows,
        'args': report.get('args') or {},
    }
