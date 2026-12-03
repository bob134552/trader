# Trading App

![tests](https://github.com/bob134552/trader/actions/workflows/tests.yml/badge.svg)

A local AI-driven stock trading app. A LightGBM model generates directional signals from technical indicators, filtered by a news sentiment gate. A deterministic risk engine checks every signal before any order is placed. A Django dashboard lets you monitor positions, review signal history, tweak risk settings, and watch real-time charts. All trading is paper-only by default.

## Backtest results (out-of-sample, after costs)

Walk-forward test of the LightGBM signal alone, 2018–2025, on 10 large caps
(AAPL MSFT NVDA AMZN GOOGL META JPM XOM JNJ PG), $100k start, 0.10% cost per fill.
Every day scored was unseen by the model that traded it. The benchmarks are
buy-and-hold over exactly the same dates, using dividend-adjusted prices.

|  | Return | CAGR | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| **Strategy** (2,037 fills, 89% invested on average) | 92.0% | 12.9% | 0.65 | -39.2% |
| SPY buy-and-hold | 125.7% | 16.3% | 0.97 | -24.5% |
| Same 10 stocks, equal-weight buy-and-hold | 308.7% | 29.8% | 1.27 | -28.2% |

**The model does not beat buy-and-hold:** -3.4 points a year of CAGR against SPY,
with a deeper drawdown. That is the honest baseline every change to the model now
has to beat.

Caveats:
- The 10 stocks were chosen in 2026, so the universe has survivorship bias.
  That inflates the equal-weight benchmark more than the strategy.
- The backtest covers the model only. The live sentiment gate, VIX regime,
  congressional-trade filter and risk engine are not simulated.

Reproduce:

```bash
python manage.py run_backtest --symbols AAPL MSFT NVDA AMZN GOOGL META JPM XOM JNJ PG --start 2018-01-01 --end 2025-12-31 --windows 5
```

---

## Stack

| Layer | Technology |
|---|---|
| Web framework | Django 6 |
| ML model | LightGBM (3-class multiclass: SHORT / HOLD / LONG) |
| Technical indicators | pandas-ta (MACD, Bollinger Bands, ATR, volume ratio, return momentum, overnight gap, SPY-relative return, RSI extreme) |
| News sentiment | FinBERT (`ProsusAI/finbert`) with VADER fallback |
| Broker | Alpaca Markets (paper trading via alpaca-py) |
| Scheduler | APScheduler 3 + django-apscheduler (DB-persisted) |
| Database | SQLite (dev) / PostgreSQL (prod) |
| Dashboard updates | django-htmx |
| Hot reload (dev) | django-browser-reload |

---

## Prerequisites

- **Python 3.13** — required. 3.14 breaks numba (LightGBM dependency). Check with `py -0` on Windows or `python3 --version` on Mac/Linux.
- **Alpaca Markets account** — free paper trading at [alpaca.markets](https://alpaca.markets). No funded account needed.
- Git.

---

## 1. Get Alpaca API Keys

1. Sign up at [https://alpaca.markets](https://alpaca.markets).
2. Switch to **Paper Trading** using the toggle in the top-left.
3. Go to **Overview → API Keys → Generate New Key**.
4. Copy both the **API Key ID** and the **Secret Key** — the secret is only shown once.

---

## 2. Clone and Set Up the Environment

```bash
git clone https://github.com/bob134552/trader.git
cd trader

# Create a virtual environment with Python 3.13
py -3.13 -m venv env          # Windows
python3.13 -m venv env        # Mac/Linux

# Activate
.\env\Scripts\Activate.ps1    # Windows PowerShell
source env/bin/activate        # Mac/Linux

pip install -r requirements.txt
pip install --no-deps -r requirements-nodeps.txt   # pandas-ta, see note below

# Optional: FinBERT news sentiment (~2 GB). Without it the app uses VADER.
pip install -r requirements-finbert.txt
```

`requirements.txt` lists only the packages the code imports; pip pulls in the rest.
`pandas-ta` is installed separately with `--no-deps` because it pins `numba==0.61.2`,
which clashes with `lib-pybroker`'s `numba>=0.64`. It runs fine on the newer numba.

---

## 3. Configure Environment Variables

Copy the template and fill in your values:

```bash
cp .env.example .env        # Mac/Linux
copy .env.example .env      # Windows
```

```env
DEBUG=True
SECRET_KEY=replace-this-with-a-long-random-string
ALPACA_API_KEY=your-alpaca-api-key-id
ALPACA_SECRET_KEY=your-alpaca-secret-key
```

| Variable | Default | Notes |
|---|---|---|
| `DEBUG` | `False` | Set `True` on your own machine. Leave it off anywhere else. |
| `SECRET_KEY` | none | Required when `DEBUG` is off: the app refuses to start without it. With `DEBUG=True` a throwaway dev key is used if it is blank. |
| `ALLOWED_HOSTS` | `localhost,127.0.0.1,[::1]` | Comma-separated. Add your hostname or LAN IP to reach the dashboard from another device. |
| `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` | none | Paper keys from step 1. Trading is always paper (see below). |
| `QUIVER_API_KEY` | none | Optional. Congressional-trade data; the job skips itself without it. |
| `DB_ENGINE` + `DB_*` | SQLite | Set `DB_ENGINE=postgres` and the `DB_*` values to use PostgreSQL. |

Generate a secure `SECRET_KEY`:

```bash
python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
```

**Paper only.** Every Alpaca client is hard-coded to `paper=True`, so orders always go to your paper account. `ALPACA_PAPER` is no longer read. Use your paper key pair.

> `.env` is in `.gitignore` and will never be committed.

---

## 4. Database Setup

```bash
python manage.py migrate
```

Creates the SQLite database (`db.sqlite3`) with all tables for symbols, bars, signals, orders, positions, portfolio snapshots, and APScheduler job records.

---

## 5. Create an Admin User

```bash
python manage.py createsuperuser
```

Gives access to Django admin at `http://localhost:8000/admin` — useful for managing watchlists, reviewing signals, and loading risk profile presets.

---

## 6. Populate the Trading Universe

Run once to pull all tradeable US equities from Alpaca and apply liquidity filters:

```bash
python manage.py populate_universe
```

Default filters:

| Filter | Default | Rationale |
|---|---|---|
| Minimum price | $5 | Avoids penny stocks and reverse-split traps |
| Minimum 30-day avg volume | 500,000 shares | Ensures enough liquidity to enter and exit without slippage |
| Maximum symbols | 200 | Keeps inference time reasonable on a local machine |

```bash
# Adjust filters if needed
python manage.py populate_universe --min-price 10 --min-volume 1000000 --max-symbols 100
```

Re-run weekly to refresh the universe as stocks list and delist.

**Watchlist override**: Add tickers to the `watchlist` field in `StrategyConfig` (via admin or the settings page) to restrict trading to specific symbols. An empty watchlist means "scan everything in the Symbol table."

---

## 7. Backfill Historical Bars

Populates the `Bar` table from Alpaca (required for model inference):

```bash
python manage.py backfill_bars

# Custom date range or specific symbols
python manage.py backfill_bars --days 365
python manage.py backfill_bars --symbols AAPL MSFT NVDA
```

---

## 8. Train the Model

Downloads historical daily bars from Yahoo Finance (no extra API key) and trains the LightGBM 3-class classifier (SHORT / HOLD / LONG). The model is saved as `models/lgbm_YYYYMMDD_HHMMSS.pkl` with a companion JSON sidecar storing validation loss, feature list, and training metadata. A regression gate rejects a new model if its validation loss is worse than the previous one.

```bash
python manage.py train_model

# Specify symbols and history length explicitly
python manage.py train_model --symbols AAPL TSLA MSFT --years 5 --rounds 500
```

The command prints the top 5 most predictive features after training.

---

## 9. Run a Backtest (Optional but Recommended)

Walk-forward backtest using PyBroker. Trains on the first 70% of each window and tests on the remaining 30%. Each fill is charged `--cost-pct` (default 0.10% of order value) for commission and slippage. The command prints the strategy next to SPY and equal-weight buy-and-hold of the same symbols over the same out-of-sample dates. Results are saved to the DB and visible at `/backtests/`.

```bash
python manage.py run_backtest

# Customise the date range and number of windows
python manage.py run_backtest --symbols AAPL TSLA --start 2021-01-01 --windows 5 --cash 100000 --cost-pct 0.05
```

Review the results before enabling auto-trade.

### SMA crossover baseline

A simple rule-based baseline to compare the model against. Buys when the fast SMA crosses above the slow SMA, sells on the reverse cross. Uses only the daily bars already stored in `market.Bar` (no network), so sync bars first.

```bash
python manage.py run_sma_backtest --symbols SPY AAPL --fast 20 --slow 50
python manage.py run_sma_backtest --symbols SPY --fast 50 --slow 200 --start 2018-01-01 --cost-pct 0.05 --no-save
```

Runs are saved to `/backtests/` with model version `sma_<fast>_<slow>` unless `--no-save` is passed.

### Running these from the dashboard

The Backtests page has **Run** buttons for `evaluate_model`, `run_sma_backtest` and `run_backtest`, with the common options (symbols, dates, folds/windows, SMA lengths). A run goes to the scheduler inside the server process (no Redis or Celery needed) and runs as a child `python manage.py ...` process, so the page never freezes. A *Recent runs* panel polls every 3 s while a run is active, shows the last lines of output, and links to the new backtest or evaluation when it finishes.

- Staff accounts only (a `createsuperuser` account is staff).
- One run of each kind at a time. None of these commands place orders.
- A run whose server stopped is marked failed within a minute. Run it again.
- `evaluate_model` and `run_backtest` download prices from Yahoo, so the machine running the server needs internet access.

---

## 10. Run the Development Server

```bash
python manage.py runserver
```

APScheduler starts automatically. On weekdays:

| Time (US Eastern) | Job |
|---|---|
| 09:29 | Clear daily trading-halt flag (reset after previous day's loss cap trigger) |
| 09:30 | Fetch last 24h of Alpaca news, score sentiment with FinBERT/VADER, store in DB |
| 09:32 | Download yesterday's daily bar for all active symbols |
| 09:37 | Run the model, apply sentiment filter, check risk rules, route approved orders |
| Every 3 min (09:00–16:00) | Sync open positions and record a portfolio snapshot |
| Friday 17:00 | Retrain LightGBM model after market close |
| Friday 17:30 | Prune APScheduler job execution records older than 7 days |

Job execution history is visible in Django admin under **Django APScheduler**.

---

## 11. Enable Auto-Trading

Auto-trading is **off by default**. Signals are generated and logged but no orders are placed.

To enable:

1. Go to `http://localhost:8000/settings/`
2. Check **Auto trade** and click **Save Settings**.
3. Verify risk limits before saving.

Or via admin: **Strategy → Strategy configs → default → Auto trade**.

---

## Dashboard Pages

| URL | Page | Description |
|---|---|---|
| `/` | Home | Equity curve, P&L by symbol chart, active model info card, live portfolio stats. Auto-refreshes every 60 s. |
| `/positions/` | Positions | Open positions table with unrealised P&L and a one-click Close button. |
| `/orders/` | Orders | Full order history, filterable by status. Shows model confidence and blocked reason per row. |
| `/signals/` | Signals | Raw signal log, filterable by direction (LONG/SHORT/HOLD). Shows indicator snapshots. |
| `/backtests/` | Backtests | Run buttons for evaluate_model and both backtests, the latest model evaluation, and history of all backtest runs with return, Sharpe, drawdown, fills, and expandable metrics detail including the benchmark comparison. |
| `/query/` | Query Model | Ad-hoc prediction: enter any ticker to get the current direction, confidence, and full indicator snapshot. |
| `/market/` | Market Watch | Live TradingView chart (with RSI + MACD studies) for any symbol in your watchlist. Metrics cards refresh every 15 s via Alpaca's snapshot API. |
| `/settings/` | Settings | Risk limits, watchlist, and auto-trade toggle. Includes quick-add preset groups (Tech, Finance, Energy, Healthcare, ETFs, etc.). |
| `/admin/` | Django Admin | Full model-level access for debugging. |

---

## Risk Settings (StrategyConfig)

All configurable at `http://localhost:8000/settings/` or in Django admin under **Strategy → Strategy configs**.

| Setting | Default | Description |
|---|---|---|
| `watchlist` | `[]` | Comma-separated tickers to restrict trading to. Empty = trade all active symbols. Use the preset group buttons on the Settings page to quickly add common groups. |
| `max_position_pct` | 10% | Max portfolio percentage per position |
| `daily_loss_cap_pct` | 2% | Halt trading if daily loss exceeds this. Sets `trading_halted = True`, auto-resets at 09:29 the next trading day. |
| `stop_loss_pct` | 2% | Per-trade stop loss |
| `min_confidence` | 60% | Minimum model confidence to act on a signal |
| `max_open_positions` | 5 | Maximum simultaneously open positions. New signals are blocked when this limit is reached. |
| `trading_halted` | False | Set automatically when the daily loss cap is breached. Can also be set manually to pause trading. |
| `auto_trade` | False | Master switch — must be True for orders to be placed |
| `enabled` | True | Kill switch — set to False to halt all activity immediately |

Three one-click presets are available on the settings page:

| Profile | Max Position | Daily Loss Cap | Stop Loss | Min Confidence |
|---|---|---|---|---|
| Conservative | 5% | 1% | 1.5% | 65% |
| Medium | 10% | 2% | 2% | 60% |
| Aggressive | 20% | 5% | 3% | 55% |

Every blocked signal is logged with the exact reason. Review them in **Orders → Orders** (status = `blocked`).

---

## How the Signal Pipeline Works

```
sync_news_sentiment()           09:30 ET
  └─ Alpaca News API → FinBERT/VADER score → NewsSentiment table

sync_bars()                     09:32 ET
  └─ Alpaca market data → Bar table

generate_and_route_signals()    09:37 ET
  ├─ Load active symbols (watchlist or full universe)
  ├─ Pre-screen: momentum + volume filter
  ├─ Load SPY bars → compute SPY relative-return series
  ├─ For each symbol:
  │   ├─ bars_as_dataframe() → load bar history from DB
  │   ├─ predict() → LightGBM 3-class inference → SHORT / HOLD / LONG + confidence
  │   ├─ Sentiment gate: suppress LONG on strong negative news (< -0.3)
  │   │                  suppress SHORT on strong positive news (> +0.3)
  │   ├─ Signal.create() → persisted to DB
  │   └─ RiskEngine.check() → approved → execute_signal() → Alpaca order
  └─ Blocked signals logged with reason
```

---

## News Sentiment

News is fetched from the Alpaca News API (same credentials, no extra key). Each headline and summary is scored with FinBERT (`ProsusAI/finbert`) if `transformers` and `torch` are installed, otherwise VADER is used as a fallback. The daily mean score per ticker is stored in `NewsSentiment` and used as a gate before signal execution:

- Score `< -0.3` → LONG signal suppressed
- Score `> +0.3` → SHORT signal suppressed
- No data for today → signal passes through (fails safe)

Tune the `STRONG = 0.3` threshold in `strategy/tasks.py`.

---

## Project Structure

```
trader/
  manage.py
  requirements.txt            ← direct dependencies
  requirements-nodeps.txt     ← pandas-ta (install with --no-deps)
  requirements-finbert.txt    ← optional FinBERT (transformers, torch)
  .env.example                ← template for .env
  .env                        ← secrets, never committed
  models/
    lgbm_YYYYMMDD_HHMMSS.pkl  ← trained model (timestamped, created by train_model)
    lgbm_YYYYMMDD_HHMMSS.json ← sidecar: val_loss, feature_cols, trained_at, num_rounds
  config/
    settings.py
    scheduler.py              ← APScheduler job definitions (7 jobs)
    urls.py, wsgi.py
  market/
    models.py                 ← Symbol, Bar, NewsSentiment
    services/
      alpaca.py               ← bar sync, latest price, news fetch
    tasks.py                  ← sync_bars, sync_news_sentiment (FinBERT/VADER scoring)
    management/commands/
      populate_universe.py    ← python manage.py populate_universe
      backfill_bars.py        ← python manage.py backfill_bars
  strategy/
    models.py                 ← StrategyConfig, Signal, BacktestRun
    indicators.py             ← pandas-ta feature definitions (18 features)
    agent.py                  ← LightGBM train + predict (3-class multiclass)
    risk.py                   ← RiskEngine: halted check, confidence, loss cap, max open positions
    tasks.py                  ← generate_and_route_signals, reset_trading_halt, retrain_model
    management/commands/
      train_model.py          ← python manage.py train_model
      run_backtest.py         ← python manage.py run_backtest (saves BacktestRun to DB)
  orders/
    models.py                 ← Order, Position, PortfolioSnapshot
    executor.py               ← qty calculation + Alpaca order submission
    tasks.py                  ← sync_positions_and_snapshot
  dashboard/
    views.py                  ← home, positions, orders, signals, backtests, query, settings, market watch
    forms.py                  ← StrategyConfigForm with watchlist text conversion
    urls.py
    templates/dashboard/
      base.html               ← sidebar + top bar (PAPER badge, strategy state, Halt trading)
      home.html               ← equity curve, P&L chart, model info card, portfolio stats
      positions.html          ← open positions with close button
      orders.html             ← order history, filterable by status
      signals.html            ← signal log, filterable by direction
      backtests.html          ← backtest history table with expandable metrics
      query.html              ← ad-hoc model query by ticker
      market.html             ← TradingView chart + live metrics cards
      settings.html           ← risk settings form with preset watchlist groups
      login.html
      partials/
        portfolio_stats.html  ← HTMX stat cards (equity, cash, buying power, P&L, win rate)
        equity_chart.html     ← TradingView lightweight-charts area chart
        positions_table.html  ← HTMX-refreshable positions table
    context_processors.py     ← strategy state + last sync time for the top bar
    static/dashboard/
      css/app.css             ← compiled Tailwind (committed, see below)
      vendor/                 ← htmx 2.0.4, lightweight-charts 4.2.3 (pinned, served locally)
    static_src/tailwind.css   ← Tailwind source
        stock_snapshot.html   ← HTMX metrics cards for market watch (15 s refresh)
  logs/
    trader.log                ← rotating app log (10 MB, 5 backups)
```

---

## Tests

```bash
python manage.py test
```

Tests need `SECRET_KEY` or `DEBUG=True` in `.env` like the app does.

These cover the risk engine (every veto rule), position sizing, the benchmark maths, a check that no indicator feature uses future bars, and the backtest's data handling. CI runs them on every push (`.github/workflows/tests.yml`).

---

## Going Live (Read Before Flipping the Switch)

1. Run paper trading for at least **10 full market sessions** and compare live results to the backtest.
2. Review every blocked and filled order in the admin.
3. Set conservative risk limits first: `max_position_pct = 5`, `daily_loss_cap_pct = 1`.
4. Live trading is disabled in code: every `TradingClient(...)` is built with `paper=True`. Going live needs a deliberate code change to those calls, not an env flag.
5. Alpaca's paper and live environments use separate API keys — generate a new key pair in the **Live Trading** section of the Alpaca dashboard.

> The app submits market orders only. For live trading, consider adding bracket orders (stop loss + take profit) in `orders/executor.py` before going live.


## Rebuilding the CSS

The dashboard ships a compiled Tailwind stylesheet at `dashboard/static/dashboard/css/app.css`,
so nothing loads from a CDN. After adding Tailwind classes to a template, rebuild it with the
[standalone Tailwind CLI v3.4.17](https://github.com/tailwindlabs/tailwindcss/releases/tag/v3.4.17)
(a single binary, no Node needed; on Windows download `tailwindcss-windows-x64.exe`):

```
tailwindcss -i dashboard/static_src/tailwind.css -o dashboard/static/dashboard/css/app.css --minify
```

Commit the updated `app.css`. Classes are picked up from the templates and `dashboard/forms.py`
(see `tailwind.config.js`).
