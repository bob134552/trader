# Trading App

A local AI-driven stock trading app. A LightGBM model generates directional signals from technical indicators. A deterministic risk engine gates every signal before any order is placed. A Django dashboard lets you monitor positions, review signal history, tweak risk settings, and watch real-time charts. All trading is paper-only by default.

---

## Stack

| Layer | Technology |
|---|---|
| Web framework | Django 6 |
| ML model | LightGBM (binary classifier) |
| Technical indicators | pandas-ta (RSI, SMA, MACD, Bollinger Bands, volume ratio) |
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

Downloads historical daily bars from Yahoo Finance (no API key needed) and trains the LightGBM classifier. The trained model is saved to `models/lgbm.pkl`.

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
| 09:32 | Download yesterday's daily bar for all active symbols |
| 09:37 | Run the model, generate signals, check risk rules, route approved orders |
| Every 5 min (09:00–16:00) | Sync open positions and record a portfolio snapshot |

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
| `/` | Home | Equity curve + live portfolio stats (cash, buying power, daily P&L). Auto-refreshes every 60 s. |
| `/positions/` | Positions | Open positions table with unrealised P&L and a one-click Close button. |
| `/orders/` | Orders | Full order history, filterable by status. Shows model confidence and blocked reason per row. |
| `/signals/` | Signals | Raw signal log, filterable by direction (LONG/SHORT/HOLD). Shows RSI, MACD, BBP snapshots. |
| `/market/` | Market Watch | Live TradingView chart (with RSI + MACD studies) for any symbol in your watchlist. Metrics cards (price, change, high, low, volume) refresh every 15 s via Alpaca's snapshot API. |
| `/settings/` | Settings | Risk limits, watchlist, and auto-trade toggle. Includes quick-add preset groups (Tech, Finance, Energy, Healthcare, ETFs, etc.). |
| `/admin/` | Django Admin | Full model-level access for debugging. |

---

## Risk Settings (StrategyConfig)

All configurable at `http://localhost:8000/settings/` or in Django admin under **Strategy → Strategy configs**.

| Setting | Default | Description |
|---|---|---|
| `watchlist` | `[]` | Comma-separated tickers to restrict trading to. Empty = trade all active symbols from `populate_universe`. Use the preset group buttons on the Settings page to quickly add common groups. |
| `max_position_pct` | 10% | Max portfolio percentage per position |
| `daily_loss_cap_pct` | 2% | Halt trading if daily loss exceeds this |
| `stop_loss_pct` | 2% | Per-trade stop loss (for future implementation) |
| `min_confidence` | 60% | Minimum model confidence to act on a signal |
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
    lgbm.pkl                  ← trained model (created by train_model)
  config/
    settings.py
    scheduler.py              ← APScheduler job definitions
    urls.py, wsgi.py
  market/
    models.py                 ← Symbol, Bar
    services/
      alpaca.py               ← bar sync + latest price via Alpaca
    tasks.py                  ← sync_bars scheduled task
  strategy/
    models.py                 ← StrategyConfig, Signal
    indicators.py             ← pandas-ta feature definitions
    agent.py                  ← LightGBM train + predict
    risk.py                   ← RiskEngine, rule checks
    tasks.py                  ← generate_and_route_signals scheduled task
    management/commands/
      train_model.py          ← python manage.py train_model
      run_backtest.py         ← python manage.py run_backtest
  orders/
    models.py                 ← Order, Position, PortfolioSnapshot
    executor.py               ← qty calc + Alpaca order submission
    tasks.py                  ← sync_positions_and_snapshot scheduled task
  dashboard/
    views.py                  ← home, positions, orders, signals, settings, market watch
    forms.py                  ← StrategyConfigForm with watchlist text conversion
    urls.py
    templates/dashboard/
      base.html               ← dark zinc layout, nav, HTMX + Tailwind CDN
      home.html               ← equity curve + portfolio stats
      positions.html          ← open positions with close button
      orders.html             ← order history, filterable by status
      signals.html            ← signal log, filterable by direction
      market.html             ← TradingView chart + live metrics cards
      settings.html           ← risk settings form with preset watchlist groups
      login.html
      partials/
        portfolio_stats.html  ← HTMX stat cards (equity, cash, buying power, P&L)
        equity_chart.html     ← TradingView lightweight-charts area chart
        positions_table.html  ← HTMX-refreshable positions table
        stock_snapshot.html   ← HTMX metrics cards for market watch (15 s refresh)
```

---

## Going Live (Read Before Flipping the Switch)

1. Run paper trading for at least **10 full market sessions** and compare live results to the backtest.
2. Review every blocked and filled order in the admin.
3. Set reasonable risk limits in `StrategyConfig` — start with `max_position_pct = 5` and `daily_loss_cap_pct = 1`.
4. Only then set `ALPACA_PAPER=False` in `.env` and restart the server.
5. Alpaca's paper and live environments use separate API keys — generate a new key pair in the **Live Trading** section of the Alpaca dashboard.

> The app has no broker-side stop losses yet. For live trading, add a stop-loss order alongside every market entry before going live.
