"""
APScheduler setup for the trading app.

Uses django-apscheduler so job state is persisted to the DB and misfired
jobs are recorded even if the server was down when they were due.

Jobs are visible in Django admin under "Django APScheduler".

Schedule:
  09:28 ET Mon-Fri  select_watchlist (daily)  — score all symbols, pick top 50 by model confidence
  09:29 ET Mon-Fri  reset_trading_halt        — clear daily-halt flag before open
  09:30 ET Mon-Fri  sync_news_sentiment       — fetch Alpaca news, score with VADER, upsert DB
  09:32 ET Mon-Fri  sync_bars                 — download yesterday's daily bar after open
  10:02 ET Mon-Fri  generate_and_route        — run signals after bars are synced (~27 min sync)
  every 3m  Mon-Fri  sync_positions_snapshot  — keep positions + portfolio up to date
  every 30m Mon-Fri  sync_hourly_bars         — keep intraday bars fresh (watchlist only)
  17:00 ET Fri       retrain_model            — weekly LightGBM retrain after market close
  19:00 ET Fri       select_watchlist (weekly)— rebuild watchlist with the freshly retrained model
  17:30 ET Fri       delete_old_job_executions — prune APScheduler records older than 7 days
"""

import logging
import os

from apscheduler.jobstores.memory import MemoryJobStore
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from django_apscheduler.jobstores import DjangoJobStore
from django_apscheduler.models import DjangoJobExecution

logger = logging.getLogger(__name__)

_scheduler: BackgroundScheduler | None = None

NY_TZ = 'America/New_York'

# One-off dashboard runs (dashboard/jobs.py). Kept in memory, not the DB store,
# so a restart never replays a half-finished backtest.
MANUAL_JOBSTORE = 'manual'


def get_scheduler() -> BackgroundScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = BackgroundScheduler(timezone=NY_TZ)
        _scheduler.add_jobstore(DjangoJobStore(), 'default')
        _scheduler.add_jobstore(MemoryJobStore(), MANUAL_JOBSTORE)
    return _scheduler


def delete_old_job_executions(max_age_seconds: int = 604_800):
    """Prune job execution records older than max_age_seconds (default: 7 days)."""
    DjangoJobExecution.objects.delete_old_job_executions(max_age_seconds)  # type: ignore[attr-defined]


def start():
    """
    Register all scheduled jobs and start the background scheduler.
    Safe to call from AppConfig.ready(); guards against double-start in
    Django's dev auto-reloader by checking RUN_MAIN.
    """
    if os.environ.get('RUN_MAIN') != 'true' and os.environ.get('DJANGO_SETTINGS_MODULE'):
        # In the reloader's parent process, skip starting the scheduler.
        # The child process (RUN_MAIN=true) will start it.
        return

    from market.tasks import sync_bars, sync_hourly_bars, sync_news_sentiment, sync_vix_daily, sync_congress_trades, sync_gov_awards
    from orders.tasks import sync_positions_and_snapshot
    from strategy.tasks import (
        generate_and_route_signals,
        reset_trading_halt,
        retrain_model,
    )

    scheduler = get_scheduler()

    if scheduler.running:
        return

    # Re-score all symbols and pick the top 50 before each open.
    # scheduler.add_job(
    #     select_watchlist,
    #     CronTrigger(day_of_week='mon-fri', hour=9, minute=28, timezone=NY_TZ),
    #     id='select_watchlist_daily',
    #     replace_existing=True,
    #     misfire_grace_time=60,
    # )

    scheduler.add_job(
        reset_trading_halt,
        CronTrigger(day_of_week='mon-fri', hour=9, minute=29, timezone=NY_TZ),
        id='reset_trading_halt',
        replace_existing=True,
        misfire_grace_time=60,
    )

    scheduler.add_job(
        sync_news_sentiment,
        CronTrigger(day_of_week='mon-fri', hour=9, minute=30, timezone=NY_TZ),
        id='sync_news_sentiment',
        replace_existing=True,
        misfire_grace_time=300,
    )

    scheduler.add_job(
        sync_bars,
        CronTrigger(day_of_week='mon-fri', hour=9, minute=32, timezone=NY_TZ),
        id='sync_bars',
        replace_existing=True,
        misfire_grace_time=300,  # allow up to 5 min late
    )

    scheduler.add_job(
        sync_vix_daily,
        CronTrigger(day_of_week='mon-fri', hour=9, minute=31, timezone=NY_TZ),
        id='sync_vix_daily',
        replace_existing=True,
        misfire_grace_time=300,
    )

    scheduler.add_job(
        sync_congress_trades,
        CronTrigger(day_of_week='mon-fri', hour=9, minute=33, timezone=NY_TZ),
        id='sync_congress_trades',
        replace_existing=True,
        misfire_grace_time=300,
    )

    scheduler.add_job(
        sync_gov_awards,
        CronTrigger(day_of_week='mon-fri', hour=9, minute=35, timezone=NY_TZ),
        id='sync_gov_awards',
        replace_existing=True,
        misfire_grace_time=300,
    )

    scheduler.add_job(
        generate_and_route_signals,
        CronTrigger(day_of_week='mon-fri', hour=10, minute=2, timezone=NY_TZ),
        id='generate_and_route_signals',
        replace_existing=True,
        misfire_grace_time=300,
    )

    # Midday re-scan: run the same signal function a second time so intraday
    # momentum changes (hourly bars, updated sentiment) get a chance to act.
    scheduler.add_job(
        sync_news_sentiment,
        CronTrigger(day_of_week='mon-fri', hour=12, minute=28, timezone=NY_TZ),
        id='sync_news_sentiment_midday',
        replace_existing=True,
        misfire_grace_time=300,
    )

    scheduler.add_job(
        generate_and_route_signals,
        CronTrigger(day_of_week='mon-fri', hour=12, minute=30, timezone=NY_TZ),
        id='generate_and_route_signals_midday',
        replace_existing=True,
        misfire_grace_time=300,
    )

    scheduler.add_job(
        sync_positions_and_snapshot,
        CronTrigger(day_of_week='mon-fri', hour='9-16', minute='*/3', timezone=NY_TZ),
        id='sync_positions_and_snapshot',
        replace_existing=True,
        misfire_grace_time=60,
    )

    scheduler.add_job(
        sync_hourly_bars,
        CronTrigger(
            day_of_week='mon-fri', hour='9-15', minute='*/30', timezone=NY_TZ
        ),
        id='sync_hourly_bars',
        replace_existing=True,
        misfire_grace_time=300,
    )

    # Retrain after Friday's close so the model is ready for Monday.
    scheduler.add_job(
        retrain_model,
        CronTrigger(day_of_week='fri', hour=17, minute=0, timezone=NY_TZ),
        id='retrain_model',
        replace_existing=True,
        misfire_grace_time=3600,
    )

    # After retrain completes, re-score and rebuild the watchlist for next week.
    # scheduler.add_job(
    #     select_watchlist,
    #     CronTrigger(day_of_week='fri', hour=19, minute=0, timezone=NY_TZ),
    #     id='select_watchlist_weekly',
    #     replace_existing=True,
    #     misfire_grace_time=3600,
    # )

    # Prune old execution records 30 min after retrain kicks off.
    scheduler.add_job(
        delete_old_job_executions,
        CronTrigger(day_of_week='fri', hour=17, minute=30, timezone=NY_TZ),
        id='delete_old_job_executions',
        replace_existing=True,
        misfire_grace_time=3600,
    )

    # Dashboard runs whose runner died with the last server process.
    try:
        from dashboard.jobs import mark_orphans
        orphans = mark_orphans()
        if orphans:
            logger.warning('Marked %d dashboard job(s) left by the last shutdown as failed', orphans)
    except Exception:
        logger.exception('Could not check for orphaned dashboard jobs')

    scheduler.start()
    logger.info('Scheduler started with %d jobs', len(scheduler.get_jobs()))
