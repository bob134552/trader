"""
Honest out-of-sample evaluation of the signal model.

Pure functions (no Django, no network) so they can be unit-tested and so the
judge is the same code whichever model variant it scores.

Why this exists: agent.train() validates on the last 20% of *rows*, but the
training frame is concatenated symbol by symbol, so that slice is the last one
or two tickers over the same dates as training, not the most recent dates.
This module instead splits by date, purges an embargo gap between train and
test, and scores every variant against a no-skill baseline.

Variants:
  v1          the live pipeline as it is: FEATURE_COLS, fixed 0.75% label,
              LGB_PARAMS, SIGNAL_THRESHOLD rule.
  v2_features scale-free features, everything else as v1.
  v2          scale-free features + volatility-scaled labels + more
              regularised trees + a signal cut-off picked on inner validation.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .benchmark import buy_and_hold_equity, perf_stats
from .indicators import FEATURE_COLS, add_indicators

SHORT, HOLD, LONG = 0, 1, 2

# Mirrors strategy.agent constants. Kept here so this module never imports
# Django settings; tests assert they stay equal.
V1_LABEL_THRESHOLD = 0.0075
V1_SIGNAL_THRESHOLD = 0.30
V1_PARAMS = {
    'objective': 'multiclass', 'num_class': 3, 'metric': 'multi_logloss',
    'num_leaves': 31, 'learning_rate': 0.05, 'feature_fraction': 0.8,
    'bagging_fraction': 0.8, 'bagging_freq': 5, 'min_child_samples': 20,
    'is_unbalance': True, 'verbose': -1,
}
V2_PARAMS = {
    'objective': 'multiclass', 'num_class': 3, 'metric': 'multi_logloss',
    'num_leaves': 15, 'learning_rate': 0.03, 'feature_fraction': 0.7,
    'bagging_fraction': 0.7, 'bagging_freq': 1, 'min_child_samples': 200,
    'lambda_l2': 10.0, 'verbose': -1, 'seed': 7,
}

# Scale-free: every value means the same thing for a $20 and a $2,000 stock.
V2_FEATURES = [
    'macd_pct', 'macdh_pct', 'macds_pct', 'BBB_20_2.0', 'BBP_20_2.0',
    'volume_ratio', 'return_1d', 'return_5d', 'return_20d', 'atr_14_pct',
    'overnight_gap', 'hl_ratio', 'return_1d_vol_adj', 'rsi_14', 'rsi_extreme',
    'spy_relative', 'dist_sma50', 'vol_20',
    # Market regime (same for every symbol on a date).
    'spy_return_5d', 'spy_return_20d', 'spy_vol_20',
    # Cross-sectional: where this stock ranks among the universe today.
    'xs_rank_return_5d', 'xs_rank_return_20d', 'xs_rank_vol_20',
]

XS_HORIZON = 10           # v3 label: 10-day forward return minus SPY's
XS_TOP_FRAC = 0.20        # v3: hold the top 20% of the universe each day
V3_BASE_FEATURES = [f for f in V2_FEATURES
                    if not f.startswith(('spy_', 'xs_rank_'))] + [
    'mom_12_1', 'rev_1m', 'resid_vol_60', 'dist_52w_high']
V3_FEATURES = [f'r_{f}' for f in V3_BASE_FEATURES] + ['spy_return_5d', 'spy_return_20d', 'spy_vol_20']
V3_PARAMS = {
    'objective': 'lambdarank', 'metric': 'ndcg', 'ndcg_eval_at': [5],
    'num_leaves': 15, 'learning_rate': 0.03, 'feature_fraction': 0.7,
    'bagging_fraction': 0.7, 'bagging_freq': 1, 'min_child_samples': 200,
    'lambda_l2': 10.0, 'verbose': -1, 'seed': 7,
}

VARIANTS = {
    'v1': {'features': FEATURE_COLS, 'label': 'fixed', 'params': V1_PARAMS,
           'signal': 'v1_threshold'},
    'v2_features': {'features': V2_FEATURES, 'label': 'fixed', 'params': V1_PARAMS,
                    'signal': 'v1_threshold'},
    'v2': {'features': V2_FEATURES, 'label': 'vol', 'params': V2_PARAMS,
           'signal': 'edge_quantile'},
    'v3_xs': {'features': V3_FEATURES, 'label': 'xs', 'params': V3_PARAMS,
              'signal': 'top_frac', 'full_invest': True},
}

VOL_LABEL_K = 0.5          # |next return| must exceed 0.5 daily sigmas
EDGE_QUANTILE = 0.80       # v2: trade the top 20% of (p_long - p_short)


# ---------------------------------------------------------------------------
# Panel construction
# ---------------------------------------------------------------------------

def build_panel(bars: dict[str, pd.DataFrame], spy: pd.DataFrame) -> pd.DataFrame:
    """
    One row per (date, symbol) with every feature any variant needs, the
    next-day return, and both label schemes. Sorted by date, then symbol.
    Indicators are computed per symbol so no rolling window crosses tickers.
    """
    spy = spy.sort_index()
    spy_ret = spy['close'].pct_change(fill_method=None)
    regime = pd.DataFrame({
        'spy_return_5d': spy['close'].pct_change(5, fill_method=None),
        'spy_return_20d': spy['close'].pct_change(20, fill_method=None),
        'spy_vol_20': spy_ret.rolling(20).std(),
    })

    frames = []
    for sym, df in bars.items():
        df = add_indicators(df.sort_index(), spy_returns=spy_ret)
        close = df['close']
        df['macd_pct'] = df['MACD_12_26_9'] / close
        df['macdh_pct'] = df['MACDh_12_26_9'] / close
        df['macds_pct'] = df['MACDs_12_26_9'] / close
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        df['rsi_14'] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
        df['dist_sma50'] = close / close.rolling(50).mean() - 1
        df['vol_20'] = df['return_1d'].rolling(20).std()
        df = df.join(regime, how='left')
        df['next_return'] = close.shift(-1) / close - 1
        # v3: slower, documented anomalies.
        df['mom_12_1'] = close.shift(21) / close.shift(252) - 1
        df['rev_1m'] = df['return_20d']
        excess = df['return_1d'] - spy_ret.reindex(df.index)
        df['resid_vol_60'] = excess.rolling(60).std()
        df['dist_52w_high'] = close / close.rolling(252).max() - 1
        spy_fwd = spy['close'].shift(-XS_HORIZON) / spy['close'] - 1
        df['fwd_excess'] = (close.shift(-XS_HORIZON) / close - 1) - spy_fwd.reindex(df.index)
        df['symbol'] = sym
        frames.append(df)

    panel = pd.concat(frames)
    panel.index.name = 'date'
    panel = panel.reset_index()

    for col in ('return_5d', 'return_20d', 'vol_20'):
        panel[f'xs_rank_{col}'] = panel.groupby('date')[col].rank(pct=True)
    # v3: every feature ranked within its date, so values compare across
    # stocks and regimes. Regime columns are equal within a date; keep raw.
    for col in V3_BASE_FEATURES:
        panel[f'r_{col}'] = panel.groupby('date')[col].rank(pct=True)
    # Relevance grade 0..4 = quintile of forward excess return that day.
    pct = panel.groupby('date')['fwd_excess'].rank(pct=True)
    panel['label_xs'] = np.where(pct.isna(), np.nan, np.minimum((pct * 5).fillna(0) // 1, 4))

    panel['label_fixed'] = make_labels_fixed(panel['next_return'])
    panel['label_vol'] = make_labels_vol(panel['next_return'], panel['vol_20'])
    return panel.sort_values(['date', 'symbol']).reset_index(drop=True)


def make_labels_fixed(next_return: pd.Series, threshold: float = V1_LABEL_THRESHOLD) -> pd.Series:
    lab = pd.Series(HOLD, index=next_return.index, dtype=float)
    lab[next_return > threshold] = LONG
    lab[next_return < -threshold] = SHORT
    lab[next_return.isna()] = np.nan
    return lab


def make_labels_vol(next_return: pd.Series, vol: pd.Series, k: float = VOL_LABEL_K) -> pd.Series:
    z = next_return / vol.replace(0, np.nan)
    lab = pd.Series(HOLD, index=next_return.index, dtype=float)
    lab[z > k] = LONG
    lab[z < -k] = SHORT
    lab[z.isna()] = np.nan
    return lab


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def purged_walk_forward(dates, n_folds: int = 5, min_train_frac: float = 0.4,
                        embargo: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Expanding-window folds over unique sorted dates. Each fold trains on every
    date before its test block, minus `embargo` dates next to the test block,
    so a label that looks ahead cannot see test prices. Returns (train_dates,
    test_dates) pairs of numpy datetime arrays.
    """
    uniq = np.array(sorted(pd.unique(pd.Series(dates))))
    start = int(len(uniq) * min_train_frac)
    blocks = np.array_split(np.arange(start, len(uniq)), n_folds)
    folds = []
    for block in blocks:
        if len(block) == 0:
            continue
        train_end = max(0, block[0] - embargo)
        folds.append((uniq[:train_end], uniq[block]))
    return folds


def row_order_split_report(panel: pd.DataFrame, features=FEATURE_COLS) -> dict:
    """
    What agent.train() actually validates on: frames concatenated symbol by
    symbol, last 20% of rows. Returns the symbols and dates in that slice.
    """
    clean = panel.dropna(subset=list(features) + ['label_fixed'])
    by_symbol = pd.concat([g for _, g in clean.groupby('symbol', sort=False)])
    split = int(len(by_symbol) * 0.8)
    val = by_symbol.iloc[split:]
    return {
        'val_symbols': sorted(val['symbol'].unique().tolist()),
        'val_date_min': str(pd.Timestamp(val['date'].min()).date()),
        'val_date_max': str(pd.Timestamp(val['date'].max()).date()),
        'train_date_max': str(pd.Timestamp(by_symbol.iloc[:split]['date'].max()).date()),
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def multi_logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1)
    return float(-np.mean(np.log(p[np.arange(len(y)), y.astype(int)])))


def auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Rank-based ROC AUC (Mann-Whitney). NaN if only one class present."""
    y_true = np.asarray(y_true).astype(bool)
    n_pos, n_neg = y_true.sum(), (~y_true).sum()
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = pd.Series(score).rank().to_numpy()
    return float((ranks[y_true].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# ---------------------------------------------------------------------------
# Training and scoring
# ---------------------------------------------------------------------------

def _fit(train: pd.DataFrame, features, label_col, params, max_rounds=1000):
    """Train with early stopping on the last 15% of train dates (purged)."""
    dates = np.array(sorted(train['date'].unique()))
    cut = int(len(dates) * 0.85)
    inner_tr = train[train['date'] < dates[max(0, cut - 5)]]
    inner_va = train[train['date'] >= dates[cut]]
    dtr = lgb.Dataset(inner_tr[features].to_numpy(np.float32), inner_tr[label_col].astype(int))
    dva = lgb.Dataset(inner_va[features].to_numpy(np.float32), inner_va[label_col].astype(int),
                      reference=dtr)
    model = lgb.train(params, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
    return model, inner_va


def _fit_rank(train: pd.DataFrame, features, params, embargo: int, max_rounds=1000):
    """Lambdarank grouped by date, early-stopped on the last 15% of dates."""
    train = train.sort_values(['date', 'symbol'])
    dates = np.array(sorted(train['date'].unique()))
    cut = int(len(dates) * 0.85)
    inner_tr = train[train['date'] < dates[max(0, cut - embargo)]]
    inner_va = train[train['date'] >= dates[cut]]

    def ds(d, ref=None):
        return lgb.Dataset(d[features].to_numpy(np.float32), d['label_xs'].astype(int),
                           group=d.groupby('date', sort=True).size().to_numpy(), reference=ref)
    dtr = ds(inner_tr)
    model = lgb.train(params, dtr, num_boost_round=max_rounds, valid_sets=[ds(inner_va, dtr)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
    return model


def daily_rank_ic(df: pd.DataFrame, score_col='score', target_col='fwd_excess',
                  horizon: int = XS_HORIZON) -> dict:
    """
    Spearman correlation of score vs forward excess return, per date. The
    t-stat uses every `horizon`-th date only, because overlapping forward
    windows would inflate it.
    """
    ic = df.dropna(subset=[target_col]).groupby('date').apply(
        lambda g: g[score_col].rank().corr(g[target_col].rank()) if len(g) > 2 else np.nan,
        include_groups=False).dropna()
    sparse = ic.iloc[::horizon]
    t = sparse.mean() / sparse.std() * np.sqrt(len(sparse)) if len(sparse) > 2 and sparse.std() > 0 else float('nan')
    return {'ic_mean': float(ic.mean()) if len(ic) else float('nan'), 'ic_t': float(t),
            'ic_days': int(len(ic))}


def _signals(probs: np.ndarray, rule: str, edge_cut: float | None) -> np.ndarray:
    """+1 LONG, -1 SHORT, 0 HOLD, per row."""
    p_short, p_long = probs[:, SHORT], probs[:, LONG]
    out = np.zeros(len(probs), dtype=int)
    if rule == 'v1_threshold':
        # Same order as agent.predict: LONG is checked first.
        out[p_short >= V1_SIGNAL_THRESHOLD] = -1
        out[p_long >= V1_SIGNAL_THRESHOLD] = 1
    else:
        edge = p_long - p_short
        out[edge >= edge_cut] = 1
        out[-edge >= edge_cut] = -1
    return out


def _score_rank(train, test, features, params, embargo, te_dates):
    model = _fit_rank(train, features, params, embargo)
    test = test.assign(score=model.predict(test[features].to_numpy(np.float32)))
    cut = test.groupby('date')['score'].rank(pct=True, ascending=False)
    sig = np.where(cut <= XS_TOP_FRAC, 1, 0)
    longs = sig == 1
    up = (test['fwd_excess'] > 0).to_numpy()
    fwd = test['fwd_excess'].to_numpy()
    row = {
        'test_start': str(pd.Timestamp(te_dates[0]).date()),
        'test_end': str(pd.Timestamp(te_dates[-1]).date()),
        'n_test': int(len(test)),
        'rounds': int(model.best_iteration or model.num_trees()),
        'skill_pct': float('nan'),
        'auc_up_edge': auc(up, test['score'].to_numpy()),
        'long_coverage_pct': float(longs.mean() * 100),
        'long_hit_rate_pct': float(up[longs].mean() * 100) if longs.any() else float('nan'),
        'base_up_rate_pct': float(up.mean() * 100),
        'long_mean_bps': float(np.nanmean(fwd[longs]) * 1e4) if longs.any() else float('nan'),
        'base_mean_bps': float(np.nanmean(fwd) * 1e4),
        **daily_rank_ic(test),
    }
    pred = test[['date', 'symbol', 'next_return']].assign(signal=sig)
    return row, pred


def evaluate_holdout(panel: pd.DataFrame, name: str, holdout_start: str, embargo=5) -> dict:
    """Train once on everything before holdout_start (purged), score after it."""
    cfg = VARIANTS[name]
    features, label_col = list(cfg['features']), f'label_{cfg["label"]}'
    data = panel.dropna(subset=features + [label_col]).copy()
    if cfg['label'] == 'xs':
        embargo = max(embargo, XS_HORIZON)
    uniq = np.array(sorted(data['date'].unique()))
    h = int(np.searchsorted(uniq, np.datetime64(pd.Timestamp(holdout_start))))
    tr_dates, te_dates = uniq[:max(0, h - embargo)], uniq[h:]
    train, test = data[data['date'].isin(tr_dates)], data[data['date'].isin(te_dates)]
    if len(test) == 0:
        return {}
    if cfg['label'] == 'xs':
        row, pred = _score_rank(train, test, features, cfg['params'], embargo, te_dates)
    else:
        model, _ = _fit(train, features, label_col, cfg['params'])
        probs = model.predict(test[features].to_numpy(np.float32))
        sig = _signals(probs, 'v1_threshold' if cfg['signal'] == 'v1_threshold' else 'edge_quantile',
                       float(np.quantile(np.abs(probs[:, LONG] - probs[:, SHORT]), EDGE_QUANTILE)))
        up = test['next_return'].to_numpy() > 0
        row = {'test_start': str(pd.Timestamp(te_dates[0]).date()),
               'test_end': str(pd.Timestamp(te_dates[-1]).date()),
               'auc_up_edge': auc(up, probs[:, LONG] - probs[:, SHORT])}
        pred = test[['date', 'symbol', 'next_return']].assign(signal=sig)
    return {'row': row, 'predictions': pred}


def evaluate_variant(panel: pd.DataFrame, name: str, n_folds=5, embargo=5,
                     holdout_start: str | None = None) -> dict:
    cfg = VARIANTS[name]
    features, label_col = list(cfg['features']), f'label_{cfg["label"]}'
    data = panel.dropna(subset=features + [label_col]).copy()

    if cfg['label'] == 'xs':
        embargo = max(embargo, XS_HORIZON)  # label looks 10 days ahead
    if holdout_start is not None:
        data = data[data['date'] < pd.Timestamp(holdout_start)]

    fold_rows, preds = [], []
    for k, (tr_dates, te_dates) in enumerate(purged_walk_forward(data['date'], n_folds, embargo=embargo)):
        train = data[data['date'].isin(tr_dates)]
        test = data[data['date'].isin(te_dates)]
        if cfg['label'] == 'xs':
            row, pred = _score_rank(train, test, features, cfg['params'], embargo, te_dates)
            fold_rows.append({'fold': k, **row})
            preds.append(pred)
            continue
        model, inner_va = _fit(train, features, label_col, cfg['params'])

        edge_cut = None
        if cfg['signal'] == 'edge_quantile':
            p_va = model.predict(inner_va[features].to_numpy(np.float32))
            edge_cut = float(np.quantile(np.abs(p_va[:, LONG] - p_va[:, SHORT]), EDGE_QUANTILE))

        probs = model.predict(test[features].to_numpy(np.float32))
        y = test[label_col].astype(int).to_numpy()
        prior = np.bincount(train[label_col].astype(int), minlength=3) / len(train)
        ll = multi_logloss(y, probs)
        ll_prior = multi_logloss(y, np.tile(prior, (len(y), 1)))
        sig = _signals(probs, cfg['signal'], edge_cut)
        nr = test['next_return'].to_numpy()
        up = nr > 0
        longs = sig == 1

        fold_rows.append({
            'fold': k,
            'test_start': str(pd.Timestamp(te_dates[0]).date()),
            'test_end': str(pd.Timestamp(te_dates[-1]).date()),
            'n_test': int(len(test)),
            'rounds': int(model.best_iteration or model.num_trees()),
            'logloss': ll,
            'logloss_prior': ll_prior,
            'skill_pct': (1 - ll / ll_prior) * 100,
            'auc_long': auc(y == LONG, probs[:, LONG]),
            'auc_up_edge': auc(up, probs[:, LONG] - probs[:, SHORT]),
            'long_coverage_pct': float(longs.mean() * 100),
            'long_hit_rate_pct': float(up[longs].mean() * 100) if longs.any() else float('nan'),
            'base_up_rate_pct': float(up.mean() * 100),
            'long_mean_bps': float(nr[longs].mean() * 1e4) if longs.any() else float('nan'),
            'base_mean_bps': float(nr.mean() * 1e4),
        })
        preds.append(test[['date', 'symbol', 'next_return']].assign(signal=sig))

    return {'folds': fold_rows, 'predictions': pd.concat(preds, ignore_index=True)}


# ---------------------------------------------------------------------------
# Portfolio simulation (long-only, like the live executor)
# ---------------------------------------------------------------------------

def simulate_long_only(preds: pd.DataFrame, cash: float = 100_000.0, max_position_pct: float = 10.0,
                       cost_pct: float = 0.10, hold_until_short: bool = True,
                       full_invest: bool = False) -> pd.Series:
    """
    Signals at close t are held over t -> t+1 (next_return). Each position is
    max_position_pct of equity, capped so the book never exceeds 100%. With
    hold_until_short, a LONG stays open until a SHORT signal, as in the live
    executor and run_backtest; otherwise it is held only while LONG.
    Costs are charged on turnover.
    """
    sig = preds.pivot(index='date', columns='symbol', values='signal').sort_index()
    ret = preds.pivot(index='date', columns='symbol', values='next_return').reindex(sig.index)
    if hold_until_short:
        state = sig.replace(0, np.nan).ffill().fillna(-1)
        held = (state == 1).astype(float)
    else:
        held = (sig == 1).astype(float)
    n = held.sum(axis=1)
    cap = 1.0 if full_invest else max_position_pct / 100
    per = np.minimum(cap, 1 / n.replace(0, np.nan)).fillna(0)
    weights = held.mul(per, axis=0)
    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights.iloc[0].abs().sum()
    daily = (weights * ret.fillna(0)).sum(axis=1) - turnover * cost_pct / 100
    # Return earned over t -> t+1 is booked on the next trading day.
    eq = cash * (1 + daily).cumprod().shift(1).fillna(1.0)
    return eq


def benchmarks(closes: pd.DataFrame, dates, cash: float = 100_000.0) -> dict:
    px = closes.reindex(pd.DatetimeIndex(dates)).ffill()
    syms = [c for c in px.columns if c != 'SPY']
    return {
        'spy_buy_hold': perf_stats(buy_and_hold_equity(px[['SPY']], cash)),
        'symbols_buy_hold': perf_stats(buy_and_hold_equity(px[syms], cash)),
    }


def alpha_regression(strategy_eq: pd.Series, bench: pd.DataFrame) -> dict:
    """
    OLS of daily strategy returns on daily benchmark returns (columns of
    `bench`, e.g. SPY and the equal-weight universe). Returns annualised alpha
    in % and its t-stat, plus the betas.
    """
    y = strategy_eq.pct_change()
    X = bench.reindex(strategy_eq.index).pct_change()
    d = pd.concat([y.rename('y'), X], axis=1).dropna()
    if len(d) < 30:
        return {}
    A = np.column_stack([np.ones(len(d)), d[X.columns].to_numpy()])
    coef, *_ = np.linalg.lstsq(A, d['y'].to_numpy(), rcond=None)
    resid = d['y'].to_numpy() - A @ coef
    sigma2 = resid @ resid / (len(d) - A.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(A.T @ A)))
    return {'alpha_ann_pct': float(coef[0] * 252 * 100), 'alpha_t': float(coef[0] / se[0]),
            **{f'beta_{c}': float(b) for c, b in zip(X.columns, coef[1:])}}


def equal_weight_daily(closes: pd.DataFrame, dates) -> pd.Series:
    """Daily-rebalanced equal-weight index of the non-SPY columns."""
    px = closes.reindex(pd.DatetimeIndex(dates)).ffill()
    rets = px[[c for c in px.columns if c != 'SPY']].pct_change().mean(axis=1).fillna(0)
    return (1 + rets).cumprod()


def summarize(folds: list[dict]) -> dict:
    df = pd.DataFrame(folds)
    w = df['n_test']
    skill = df['skill_pct'] if 'skill_pct' in df else pd.Series(np.nan, index=df.index)
    has_skill = skill.notna().all()
    out = {'ic_mean': float(df['ic_mean'].mean()) if 'ic_mean' in df else float('nan')}
    return out | {
        'skill_pct': float(np.average(skill, weights=w)) if has_skill else float('nan'),
        'folds_beating_prior': int((skill > 0).sum()),
        'n_folds': int(len(df)),
        'auc_up_edge': float(np.average(df['auc_up_edge'], weights=w)),
        'long_hit_rate_pct': float(np.nanmean(df['long_hit_rate_pct'])),
        'base_up_rate_pct': float(np.average(df['base_up_rate_pct'], weights=w)),
        'long_coverage_pct': float(np.average(df['long_coverage_pct'], weights=w)),
    }
