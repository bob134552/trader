# Trading App

A local AI-driven stock trading app. A LightGBM model generates directional signals from technical indicators, filtered by a news sentiment gate. A deterministic risk engine checks every signal before any order is placed. A Django dashboard lets you monitor positions, review signal history, tweak risk settings, and watch real-time charts. All trading is paper-only by default.

---

## Stack

| Layer | Technology |
|---|---|
| Web framework | Django 6.0 |
| ML model | LightGBM (3-class multiclass: SHORT / HOLD / LONG) |
| Technical indicators | pandas-ta (MACD, Bollinger Bands, ATR, volume ratio, return momentum, overnight gap, SPY-relative return, RSI extreme) |
| News sentiment | Alpaca News API + FinBERT (falls back to VADER if not installed) |
| Broker | Alpaca Markets (paper trading via alpaca-py) |
| Scheduler | APScheduler 3 + django-apscheduler (DB-persisted) |
| Database | SQLite (dev) / PostgreSQL (prod) |
| Dashboard updates | django-htmx |
| Hot reload (dev) | django-browser-reload |

---

## Prerequisites

- **Python 3.13**
- **Docker Desktop** — for PostgreSQL.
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
git clone <your-repo-url>
cd trading

# Create venv with Python 3.13
py -3.13 -m venv env          # Windows
python3.13 -m venv env        # Mac/Linux

# Activate
.\env\Scripts\Activate.ps1    # Windows PowerShell
source env/bin/activate        # Mac/Linux

pip install -r requirements.txt
```

---

## 3. Configure Environment Variables

Edit `.env` in the project root:

```env
SECRET_KEY=replace-with-a-long-random-string
ALPACA_API_KEY=your-alpaca-api-key-id
ALPACA_SECRET_KEY=your-alpaca-secret-key
ALPACA_PAPER=True

# PostgreSQL (matches docker-compose defaults)
DB_ENGINE=postgres
DB_NAME=trader
DB_USER=trader
DB_PASSWORD=trader
DB_HOST=localhost
DB_PORT=5432
```

Generate a `SECRET_KEY`:

```bash
python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
```

> `.env` is in `.gitignore` and will never be committed.

---

## 4. Start PostgreSQL

```bash
docker-compose up -d
```

---

## 5. Database Setup

```bash
python manage.py migrate
```

Creates all tables: symbols, bars, news sentiment, signals, orders, positions, portfolio snapshots, and APScheduler job records.

---

## 6. Create an Admin User

```bash
python manage.py createsuperuser
```

Gives access to Django admin at `http://localhost:8000/admin` — useful for managing watchlists, reviewing signals, and loading risk profile presets.

---

## 7. Populate the Trading Universe

Pulls all tradeable US equities from Alpaca and applies liquidity filters:

```bash
python manage.py populate_universe
```

Default filters:

| Filter | Default | Rationale |
|---|---|---|
| Minimum price | $5 | Avoids penny stocks |
| Minimum 30-day avg volume | 500,000 shares | Ensures liquidity |
| Maximum symbols | 200 | Keeps inference time reasonable |

```bash
# Custom filters
python manage.py populate_universe --min-price 10 --min-volume 1000000 --max-symbols 100
```

Re-run occasionally to refresh as stocks list and delist.

**Watchlist override**: To restrict trading to specific tickers, add them to the `watchlist` field in `StrategyConfig` (via admin or the settings page). An empty watchlist means "scan all active symbols."

---

## 8. Backfill Historical Bars

Populates the `Bar` table from Alpaca for the last 180 days (required for model inference):

```bash
python manage.py backfill_bars

# Custom date range or specific symbols
python manage.py backfill_bars --days 365
python manage.py backfill_bars --symbols AAPL MSFT NVDA
```

---

## 9. Train the Model

Downloads 3 years of daily bars from Yahoo Finance and trains the LightGBM 3-class classifier (SHORT / HOLD / LONG). Saves to `models/lgbm_YYYYMMDD_HHMMSS.pkl` with a sidecar JSON containing validation loss, feature list, and training metadata. A regression gate rejects a new model if its validation loss is worse than the previous one (unless the feature set changed).

```bash
python manage.py train_model

# Specify symbols and history explicitly
python manage.py train_model --symbols AAPL TSLA MSFT --years 5 --rounds 500
```

Training prints the top 5 most predictive features. The model is automatically retrained every Saturday at 04:00 ET while the server is running.

---

## 10. Run a Backtest (Optional)

Walk-forward backtest using PyBroker. Trains on the first 70% of each window, tests on the remaining 30%. Prints Sharpe ratio, win rate, max drawdown, and total return.

```bash
python manage.py run_backtest

python manage.py run_backtest --symbols AAPL TSLA --start 2021-01-01 --windows 5 --cash 100000
```

---

## 11. Run the Development Server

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
| Every 5 min (09:00–16:00) | Sync open positions and record a portfolio snapshot |
| Friday 17:00 | Retrain LightGBM model after market close |
| Friday 17:30 | Prune APScheduler job execution records older than 7 days |

Job execution history is visible in Django admin under **Django APScheduler**.

---

## 12. Risk Settings and Profiles

Go to `http://localhost:8000/settings/` to configure:

- **Position size** — max % of portfolio per trade
- **Daily loss cap** — halts trading if the daily loss threshold is hit
- **Stop loss** — per-trade stop loss %
- **Min signal confidence** — filters weak model predictions

Three one-click presets are available on the settings page:

| Profile | Max Position | Daily Loss Cap | Stop Loss | Min Confidence |
|---|---|---|---|---|
| Conservative | 5% | 1% | 1.5% | 65% |
| Medium | 10% | 2% | 2% | 60% |
| Aggressive | 20% | 5% | 3% | 55% |

You can also load preset profiles via Django admin: select any `StrategyConfig` row and run the **Load conservative / medium / aggressive presets** action.

---

## 13. Enable Auto-Trading

Auto-trading is **off by default**. Signals are generated and logged but no orders are placed.

To enable:

1. Go to `http://localhost:8000/settings/`
2. Check **Auto trade** and click **Save Settings**.
3. Verify risk limits before saving.

Or via admin: **Strategy → Strategy configs → default → Auto trade**.

---

## How the Signal Pipeline Works

```
sync_news_sentiment()           09:30 ET
  └─ Alpaca News API → VADER compound score → NewsSentiment table

sync_bars()                     09:32 ET
  └─ Alpaca market data → Bar table

generate_and_route_signals()    09:37 ET
  ├─ Load active symbols (watchlist or full universe)
  ├─ Pre-screen: momentum + volume filter
  ├─ Load SPY bars → compute SPY relative-return series (passed to add_indicators)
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

The sentiment score is also stored in `Signal.features` for later review. Tune the `STRONG = 0.3` threshold in `strategy/tasks.py`.

---

## Project Structure

```
trading/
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
      base.html               ← dark zinc layout, nav, HTMX + Tailwind CDN
      home.html               ← equity curve, P&L by symbol chart, model info card, portfolio stats
      positions.html          ← open positions with close button
      orders.html             ← order history, filterable by status
      signals.html            ← signal log, filterable by direction
      market.html             ← TradingView chart + live snapshot metrics
      backtests.html          ← backtest history table with expandable metrics detail
      query.html              ← ad-hoc model query: enter ticker, get direction + feature snapshot
      settings.html           ← risk settings form, preset profiles, watchlist groups
      login.html
      partials/
        portfolio_stats.html  ← HTMX stat cards (equity, cash, buying power, P&L, win rate)
        equity_chart.html     ← TradingView lightweight-charts area chart
        positions_table.html  ← HTMX-refreshable positions table
        stock_snapshot.html   ← HTMX metrics cards for market watch (15 s refresh)
  models/
    lgbm_YYYYMMDD_HHMMSS.pkl  ← trained LightGBM model (timestamped, generated by train_model)
    lgbm_YYYYMMDD_HHMMSS.json ← sidecar: val_loss, feature_cols, trained_at, num_rounds, num_bars
  logs/
    trader.log                ← rotating app log (10 MB, 5 backups)
```

---

## Going Live (Read Before Flipping the Switch)

1. Run paper trading for at least **10 full market sessions** and compare live results to the backtest.
2. Review every blocked and filled order in the admin.
3. Set conservative risk limits first: `max_position_pct = 5`, `daily_loss_cap_pct = 1`.
4. Only then set `ALPACA_PAPER=False` in `.env` and restart the server.
5. Alpaca's paper and live environments use separate API keys — generate a new key pair in the **Live Trading** section of the Alpaca dashboard.

> The app submits market orders only. For live trading, consider adding bracket orders (stop loss + take profit) in `orders/executor.py` before going live.

---

## Stack

| Layer | Technology |
|---|---|
| Web framework | Django 6 |
| ML model | LightGBM (3-class multiclass: SHORT / HOLD / LONG) |
| Technical indicators | pandas-ta (MACD, Bollinger Bands, ATR, volume ratio, return momentum, overnight gap, SPY-relative return, RSI extreme) |
| News sentiment | FinBERT (`ProsusAI/finbert`) with VADER fallback |
| Broker | Alpaca Markets (paper trading) |
| Scheduler | APScheduler (runs inside the Django process) |
| Database | SQLite (Django ORM) |
| Dashboard updates | django-htmx |
| Hot reload (dev) | django-browser-reload |

---

## Prerequisites

- **Python 3.13** — required. 3.11 and below lack pandas-ta support; 3.14 breaks numba (used by LightGBM internals). Check with `py -0` on Windows or `python3 --version` on Mac/Linux.
- **Alpaca Markets account** — free paper trading account at [alpaca.markets](https://alpaca.markets). No funded account needed for paper trading.
- Git (to clone/manage the repo).

---

## 1. Get Alpaca API Keys

1. Sign up at [https://alpaca.markets](https://alpaca.markets).
2. In the dashboard, switch to **Paper Trading** using the toggle in the top-left.
3. Go to **Overview → API Keys → Generate New Key**.
4. Copy both the **API Key ID** and the **Secret Key** — the secret is only shown once.

---

## 2. Clone and Set Up the Environment

```bash
# Clone
git clone <your-repo-url>
cd trading

# Create a virtual environment with Python 3.13
py -3.13 -m venv env          # Windows
python3.13 -m venv env        # Mac/Linux

# Activate
.\env\Scripts\Activate.ps1    # Windows PowerShell
source env/bin/activate        # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

---

## 3. Configure Environment Variables

Copy the example env file and fill in your values:

```bash
# The .env file is already present if you cloned the repo.
# Edit it directly:
```

Open `.env` in any editor:

```env
SECRET_KEY=replace-this-with-a-long-random-string
ALPACA_API_KEY=your-alpaca-api-key-id
ALPACA_SECRET_KEY=your-alpaca-secret-key
ALPACA_PAPER=True
```

**`SECRET_KEY`** — Django's cryptographic key. Generate a secure one:

```bash
python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
```

**`ALPACA_PAPER`** — keep `True` until you have verified the system works end-to-end over multiple sessions. Changing to `False` sends real orders to a live brokerage account.

> The `.env` file is in `.gitignore` and will never be committed.

---

## 4. Database Setup

```bash
python manage.py migrate
```

Creates the SQLite database (`db.sqlite3`) with all tables for symbols, bars, signals, orders, positions, and portfolio snapshots.

---

## 5. Create an Admin User

```bash
python manage.py createsuperuser
```

Use this to log in to the Django admin at `http://localhost:8000/admin` to manage your watchlist, review signals, and configure risk settings.

---

## 6. Populate the Trading Universe

You do not need to manually pick stocks. Run this once to pull all tradeable US equities from Alpaca and apply liquidity filters:

```bash
python manage.py populate_universe
```

Filters applied by default:

| Filter | Default | Rationale |
|---|---|---|
| Minimum price | $5 | Avoids penny stocks and reverse-split traps |
| Minimum 30-day avg volume | 500,000 shares | Ensures enough liquidity to enter and exit without slippage |
| Maximum symbols | 200 | Keeps inference time reasonable on a local machine |

Adjust the filters if needed:

```bash
python manage.py populate_universe --min-price 10 --min-volume 1000000 --max-symbols 100
```

Re-run weekly (or add it to the scheduler) to refresh the universe as new stocks list and others delist.

**Optional manual override**: If you want to restrict trading to specific stocks, add tickers to the `watchlist` field in `StrategyConfig` via Django admin. A non-empty watchlist overrides the full universe — the app only trades those symbols. An empty watchlist means "scan everything in the Symbol table."

---

## 7. Train the Model

Downloads historical daily bars from Yahoo Finance (no API key needed) and trains the LightGBM 3-class classifier (SHORT / HOLD / LONG). The model is saved as `models/lgbm_YYYYMMDD_HHMMSS.pkl` with a companion JSON sidecar (`lgbm_YYYYMMDD_HHMMSS.json`) storing validation loss, feature list, and training metadata. A regression gate automatically rejects a new model if its validation loss is worse than the previous one.

```bash
# Uses the watchlist from your StrategyConfig by default
python manage.py train_model

# Or specify symbols and history length explicitly
python manage.py train_model --symbols AAPL TSLA MSFT --years 5 --rounds 500
```

The command prints the top 5 most predictive features after training.

---

## 8. Run a Backtest (Optional but Recommended)

Runs a walk-forward backtest using PyBroker. Trains on the first 70% of each window and tests on the remaining 30%. Prints a metrics table with Sharpe ratio, win rate, max drawdown, and total return.

```bash
python manage.py run_backtest

# Customise the date range and number of windows
python manage.py run_backtest --symbols AAPL TSLA --start 2021-01-01 --windows 5 --cash 100000
```

Review the results before enabling auto-trade.

---

## 9. Run the Development Server

```bash
python manage.py runserver
```

The APScheduler starts automatically when the server runs. On weekdays it will:

| Time (US Eastern) | Job |
|---|---|
| 09:29 | Clear daily trading-halt flag (reset after previous day's loss cap trigger) |
| 09:30 | Fetch last 24h of Alpaca news, score sentiment with FinBERT/VADER, store in DB |
| 09:32 | Download yesterday's daily bar for all active symbols |
| 09:37 | Run the model, generate signals, check risk rules, route approved orders |
| Every 5 min (09:00–16:00) | Sync open positions and record a portfolio snapshot |
| Friday 17:00 | Retrain LightGBM model after market close |
| Friday 17:30 | Prune APScheduler job execution records older than 7 days |

---

## 10. Enable Auto-Trading

Auto-trading is **off by default**. Signals are generated and logged but no orders are placed.

To enable:

1. Go to `http://localhost:8000/settings/`
2. Check **Auto trade** and click **Save Settings**.
3. Review and adjust the risk limits on the same page before saving.

Alternatively, use Django admin at `http://localhost:8000/admin` → **Strategy → Strategy configs → default**.

---

## Dashboard Pages

| URL | Page | Description |
|---|---|---|
| `/` | Home | Equity curve, P&L by symbol chart, active model info card, live portfolio stats. Auto-refreshes every 60 s. |
| `/positions/` | Positions | Open positions table with unrealised P&L and a one-click Close button. |
| `/orders/` | Orders | Full order history, filterable by status. Shows model confidence and blocked reason per row. |
| `/signals/` | Signals | Raw signal log, filterable by direction (LONG/SHORT/HOLD). Shows indicator snapshots. |
| `/backtests/` | Backtests | History of all `run_backtest` runs with return, Sharpe, drawdown, win rate, and expandable metrics detail. |
| `/query/` | Query Model | Ad-hoc prediction: enter any ticker to get the current direction, confidence, and full indicator snapshot. |
| `/market/` | Market Watch | Live TradingView chart (with RSI + MACD studies) for any symbol in your watchlist. Metrics cards refresh every 15 s via Alpaca's snapshot API. |
| `/settings/` | Settings | Risk limits, watchlist, and auto-trade toggle. Includes quick-add preset groups (Tech, Finance, Energy, Healthcare, ETFs, etc.). |
| `/admin/` | Django Admin | Full model-level access for debugging. |

---

## Risk Settings (StrategyConfig)

All configurable at `http://localhost:8000/settings/` or in Django admin under **Strategy → Strategy configs**.

| Setting | Default | Description |
|---|---|---|
| `watchlist` | `[]` | Comma-separated tickers to restrict trading to. Empty = trade all active symbols from `populate_universe`. Use the preset group buttons on the Settings page to quickly add common groups. |
| `max_position_pct` | 10% | Max portfolio percentage per position |
| `daily_loss_cap_pct` | 2% | Halt trading if daily loss exceeds this. When triggered, sets `trading_halted = True` and blocks all further signals until reset at 09:29 the next day. |
| `stop_loss_pct` | 2% | Per-trade stop loss |
| `min_confidence` | 60% | Minimum model confidence to act on a signal |
| `max_open_positions` | 5 | Maximum number of simultaneously open positions. New signals are blocked when this limit is reached. |
| `trading_halted` | False | Set automatically when the daily loss cap is breached. Auto-resets at 09:29 ET the next trading day. Can also be set manually to pause trading. |
| `auto_trade` | False | Master switch — must be True for orders to be placed |
| `enabled` | True | Kill switch — set to False to halt all activity immediately |

Every signal that is blocked by a risk rule is logged with the exact reason. Review blocked signals in **Orders → Orders** (status = `blocked`).

---

## Project Structure

```
trading/
  manage.py
  requirements.txt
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
    executor.py               ← qty calc + Alpaca order submission
    tasks.py                  ← sync_positions_and_snapshot scheduled task
  dashboard/
    views.py                  ← home, positions, orders, signals, backtests, query, settings, market watch
    forms.py                  ← StrategyConfigForm with watchlist text conversion
    urls.py
    templates/dashboard/
      base.html               ← dark zinc layout, nav, HTMX + Tailwind CDN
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
        stock_snapshot.html   ← HTMX metrics cards for market watch (15 s refresh)
  logs/
    trader.log                ← rotating app log (10 MB, 5 backups)
```

---

## Going Live (Read Before Flipping the Switch)

1. Run paper trading for at least **10 full market sessions** and compare live results to the backtest.
2. Review every blocked and filled order in the admin.
3. Set reasonable risk limits in `StrategyConfig` — start with `max_position_pct = 5` and `daily_loss_cap_pct = 1`.
4. Only then set `ALPACA_PAPER=False` in `.env` and restart the server.
5. Alpaca's paper and live environments use separate API keys — generate a new key pair in the **Live Trading** section of the Alpaca dashboard.

> The app submits market orders only. For live trading, consider adding bracket orders (stop loss + take profit) in `orders/executor.py` before going live.
