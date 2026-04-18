"""
LightGBM signal agent.

Responsibilities:
- Train a binary classifier on indicator features from historical bars.
- Persist the trained model to disk.
- Generate LONG / SHORT / HOLD signals for the latest bar of any symbol.

The model predicts: will the next daily close be > threshold % above today's close?
  label = 1 (go LONG) if next_return > LABEL_THRESHOLD
  label = 0 (go SHORT or HOLD) otherwise
"""

import logging
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from django.conf import settings

from .indicators import FEATURE_COLS, MIN_BARS, add_indicators

logger = logging.getLogger(__name__)

MODEL_PATH = Path(settings.BASE_DIR) / 'models' / 'lgbm.pkl'

# Minimum forward return to label a bar as a LONG opportunity.
LABEL_THRESHOLD = 0.005  # 0.5 %

# Probability threshold above which we emit LONG; below (1 - threshold) we emit SHORT.
SIGNAL_THRESHOLD = 0.55

LGB_PARAMS = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'min_child_samples': 20,
    'verbose': -1,
}


def _build_labels(df: pd.DataFrame) -> pd.Series:
    """Binary label: 1 if next-bar return > LABEL_THRESHOLD, else 0."""
    future_return = df['close'].shift(-1) / df['close'] - 1
    return (future_return > LABEL_THRESHOLD).astype(int)


def train(df: pd.DataFrame, num_boost_round: int = 300, raw: bool = True) -> lgb.Booster:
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

    dataset = lgb.Dataset(X, label=y, feature_name=FEATURE_COLS, free_raw_data=False)
    model = lgb.train(LGB_PARAMS, dataset, num_boost_round=num_boost_round)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, 'wb') as fh:
        pickle.dump(model, fh)

    logger.info('Model trained on %d bars and saved to %s', len(df), MODEL_PATH)
    return model


def load_model() -> lgb.Booster | None:
    """Load the persisted model. Returns None if no model file exists yet."""
    if not MODEL_PATH.exists():
        return None
    with open(MODEL_PATH, 'rb') as fh:
        return pickle.load(fh)


def predict(df: pd.DataFrame, model: lgb.Booster | None = None) -> dict:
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
        logger.warning('No trained model found at %s; returning HOLD', MODEL_PATH)
        return {'direction': 'HOLD', 'confidence': 0.0, 'features': {}}

    df = add_indicators(df)
    latest = df[FEATURE_COLS].iloc[-1]

    if latest.isna().any():
        return {'direction': 'HOLD', 'confidence': 0.0, 'features': {}}

    X = latest.values.astype(np.float32).reshape(1, -1)
    prob = float(model.predict(X)[0])  # P(next bar up)

    if prob >= SIGNAL_THRESHOLD:
        direction = 'LONG'
        confidence = round(prob * 100, 2)
    elif prob <= (1 - SIGNAL_THRESHOLD):
        direction = 'SHORT'
        confidence = round((1 - prob) * 100, 2)
    else:
        direction = 'HOLD'
        confidence = round(max(prob, 1 - prob) * 100, 2)

    return {
        'direction': direction,
        'confidence': confidence,
        'features': latest.to_dict(),
    }
