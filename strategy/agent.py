"""
LightGBM signal agent.

Responsibilities:
- Train a multiclass classifier on indicator features from historical bars.
- Persist versioned model files with val_loss sidecars; prune old versions.
- Generate LONG / SHORT / HOLD signals for the latest bar of any symbol.

Label scheme (3-class):
  2 = LONG  if next_return >  LABEL_THRESHOLD
  0 = SHORT if next_return < -LABEL_THRESHOLD
  1 = HOLD  otherwise (dead-zone)
"""

import datetime
import json
import logging
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from django.conf import settings

from .indicators import FEATURE_COLS, MIN_BARS, add_indicators

logger = logging.getLogger(__name__)

_MODELS_DIR = Path(settings.BASE_DIR) / 'models'
_MAX_MODEL_VERSIONS = 5


def _get_model_paths() -> list[Path]:
    """Return all versioned model .pkl files, sorted oldest first."""
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(_MODELS_DIR.glob('lgbm_*.pkl'))


def _get_latest_model_path() -> Path | None:
    """
    Return the most recently trained versioned model file, or fall back
    to the legacy lgbm.pkl if no versioned files exist yet.
    """
    paths = _get_model_paths()
    if paths:
        return paths[-1]
    legacy = _MODELS_DIR / 'lgbm.pkl'
    return legacy if legacy.exists() else None


def _sidecar_path(model_path: Path) -> Path:
    """Return the JSON sidecar path for a given model .pkl file."""
    return model_path.with_suffix('.json')


def _prune_old_models() -> None:
    """Delete all but the _MAX_MODEL_VERSIONS most recent versioned models."""
    paths = _get_model_paths()
    for old in paths[:-_MAX_MODEL_VERSIONS]:
        old.unlink(missing_ok=True)
        _sidecar_path(old).unlink(missing_ok=True)
        logger.info('Pruned old model version: %s', old.name)


# Dead-zone threshold: bars with |next_return| > this get a directional label.
# Bars inside ±threshold are labelled HOLD, preventing the model from treating
# near-zero returns as either clear LONG or SHORT.
LABEL_THRESHOLD = 0.0075  # 0.75 %

# Minimum class probability required to emit a directional signal.
# In a 3-class model random chance gives ~0.33 per class; 0.30 requires the
# model to show a meaningful directional lean before emitting a signal.
SIGNAL_THRESHOLD = 0.30

LGB_PARAMS = {
    'objective': 'multiclass',
    'num_class': 3,           # 0=SHORT, 1=HOLD, 2=LONG
    'metric': 'multi_logloss',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'min_child_samples': 20,
    'is_unbalance': True,     # compensate for natural class skew in daily returns
    'verbose': -1,
}


def _build_labels(df: pd.DataFrame) -> pd.Series:
    """
    Three-class label:
      2 (LONG)  if next_return >  LABEL_THRESHOLD
      0 (SHORT) if next_return < -LABEL_THRESHOLD
      1 (HOLD)  otherwise (dead-zone: ambiguous / near-zero move)
    """
    future_return = df['close'].shift(-1) / df['close'] - 1
    labels = pd.Series(1, index=df.index, dtype=int)  # HOLD by default
    labels[future_return > LABEL_THRESHOLD] = 2        # LONG
    labels[future_return < -LABEL_THRESHOLD] = 0       # SHORT
    return labels


def train(df: pd.DataFrame, num_boost_round: int = 500, raw: bool = True) -> lgb.Booster:
    """
    Train a LightGBM model on the provided DataFrame.

    Args:
        df: When raw=True, expects OHLCV columns (indicators computed here).
            When raw=False, expects pre-built FEATURE_COLS + 'label' columns
            (use this when data from multiple symbols has already been processed
            per-symbol to avoid rolling windows crossing symbol boundaries).
        num_boost_round: Number of LightGBM boosting rounds.

    Returns:
        Trained lgb.Booster. Also saves to MODEL_PATH.
    """
    if raw:
        df = add_indicators(df)
        df['label'] = _build_labels(df)
    df = df.dropna(subset=FEATURE_COLS + ['label'])

    if len(df) < MIN_BARS:
        raise ValueError(f'Need at least {MIN_BARS} clean rows to train; got {len(df)}')

    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df['label'].values

    # Record previous best val_loss for the regression gate below.
    prev_val_loss: float | None = None
    prev_features: list = []
    latest_path = _get_latest_model_path()
    if latest_path and latest_path.name != 'lgbm.pkl':
        sidecar = _sidecar_path(latest_path)
        if sidecar.exists():
            try:
                sidecar_data = json.loads(sidecar.read_text())
                prev_val_loss = sidecar_data.get('val_loss')
                prev_features = sidecar_data.get('feature_cols', [])
            except Exception:
                prev_features = []

    # Time-based 80/20 split so validation always comes from the most recent bars.
    # Random splits leak future information across the time series.
    split = int(len(X) * 0.8)
    train_data = lgb.Dataset(
        X[:split], label=y[:split], feature_name=FEATURE_COLS, free_raw_data=False,
    )
    val_data = lgb.Dataset(X[split:], label=y[split:], reference=train_data)

    model = lgb.train(
        LGB_PARAMS,
        train_data,
        num_boost_round=num_boost_round,
        valid_sets=[val_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=100),
        ],
    )

    new_val_loss: float | None = (
        model.best_score.get('valid_0', {}).get('multi_logloss')
        or model.best_score.get('valid_0', {}).get('binary_logloss')
    )

    # Regression gate: if the new model is >=5% worse than the previous,
    # discard it and keep the existing model to avoid degrading live trading.
    # Skip the gate when the feature set has changed (apples-to-oranges
    # val_loss comparison after a deliberate feature update).
    features_changed = set(prev_features) != set(FEATURE_COLS) if prev_features else False
    if (
        not features_changed
        and prev_val_loss is not None
        and new_val_loss is not None
        and new_val_loss > prev_val_loss * 1.05
    ):
        logger.warning(
            'New model val_loss %.4f is >=5%% worse than previous '
            '%.4f; keeping existing model.',
            new_val_loss, prev_val_loss,
        )
        with open(latest_path, 'rb') as fh:
            return pickle.load(fh)

    # Save with a timestamp so each run produces a distinct file.
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    new_path = _MODELS_DIR / f'lgbm_{timestamp}.pkl'
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(new_path, 'wb') as fh:
        pickle.dump(model, fh)

    sidecar_data = {
        'val_loss': new_val_loss,
        'trained_at': datetime.datetime.now().isoformat(),
        'num_rounds': model.num_trees(),
        'num_bars': len(df),
        'feature_cols': FEATURE_COLS,
    }
    _sidecar_path(new_path).write_text(
        json.dumps(sidecar_data, indent=2)
    )

    _prune_old_models()
    logger.info(
        'Model saved to %s (val_loss=%s)',
        new_path.name,
        f'{new_val_loss:.4f}' if new_val_loss else 'n/a',
    )
    return model


def load_model() -> lgb.Booster | None:
    """Load the most recent versioned model. Falls back to legacy lgbm.pkl."""
    path = _get_latest_model_path()
    if path is None:
        return None
    with open(path, 'rb') as fh:
        return pickle.load(fh)


def predict(
    df: pd.DataFrame,
    model: lgb.Booster | None = None,
    spy_returns: pd.Series | None = None,
) -> dict:
    """
    Generate a trading signal for the latest bar in df.

    Args:
        df: OHLCV DataFrame with DatetimeIndex. Must have at least MIN_BARS rows.
        model: Pre-loaded Booster. Loads from disk if None.

    Returns:
        dict with keys:
            direction (str): 'LONG', 'SHORT', or 'HOLD'
            confidence (float): 0–100
            features (dict): indicator values used for this prediction
    """
    if model is None:
        model = load_model()

    if model is None:
        logger.warning(
            'No trained model found in %s; returning HOLD', _MODELS_DIR
        )
        return {'direction': 'HOLD', 'confidence': 0.0, 'features': {}}

    df = add_indicators(df, spy_returns=spy_returns)
    latest = df[FEATURE_COLS].iloc[-1]

    if latest.isna().any():
        return {'direction': 'HOLD', 'confidence': 0.0, 'features': {}}

    X = latest.values.astype(np.float32).reshape(1, -1)
    # model.predict returns shape (1, 3): [P(SHORT), P(HOLD), P(LONG)]
    raw = model.predict(X)[0]
    if not hasattr(raw, '__len__') or len(raw) != 3:
        logger.warning(
            'Loaded model is not 3-class; run train_model to retrain.'
            ' Returning HOLD.'
        )
        return {'direction': 'HOLD', 'confidence': 0.0, 'features': latest.to_dict()}

    p_short, p_hold, p_long = float(raw[0]), float(raw[1]), float(raw[2])

    if p_long >= SIGNAL_THRESHOLD:
        direction = 'LONG'
        confidence = round(p_long * 100, 2)
    elif p_short >= SIGNAL_THRESHOLD:
        direction = 'SHORT'
        confidence = round(p_short * 100, 2)
    else:
        direction = 'HOLD'
        confidence = round(p_hold * 100, 2)

    return {
        'direction': direction,
        'confidence': confidence,
        'features': latest.to_dict(),
    }
