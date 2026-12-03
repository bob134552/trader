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
