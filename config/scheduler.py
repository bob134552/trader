"""
APScheduler setup for the trading app.

Jobs run in a background thread inside the Django process.
Market hours are US Eastern time (America/New_York).

Schedule:
  09:32 ET  sync_bars               — download yesterday's daily bar after open
  09:37 ET  generate_and_route      — run signals after bars are synced
  every 5m  sync_positions_snapshot — keep positions + portfolio up to date
"""

import logging
import os

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

logger = logging.getLogger(__name__)

_scheduler: BackgroundScheduler | None = None

NY_TZ = 'America/New_York'


def get_scheduler() -> BackgroundScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = BackgroundScheduler(timezone=NY_TZ)
    return _scheduler


def start():
    """
    Register all scheduled jobs and start the background scheduler.
    Safe to call from AppConfig.ready(); guards against double-start in
    Django's dev auto-reloader by checking RUN_MAIN.
    """
    if os.environ.get('RUN_MAIN') != 'true' and os.environ.get('DJANGO_SETTINGS_MODULE'):
        # In the reloader's parent process, skip starting the scheduler.
        # The child process (RUN_MAIN=true) will start it.
        pass

    from market.tasks import sync_bars
    from orders.tasks import sync_positions_and_snapshot
    from strategy.tasks import generate_and_route_signals

    scheduler = get_scheduler()

    if scheduler.running:
        return

    scheduler.add_job(
        sync_bars,
        CronTrigger(day_of_week='mon-fri', hour=9, minute=32, timezone=NY_TZ),
        id='sync_bars',
        replace_existing=True,
    )

    scheduler.add_job(
        generate_and_route_signals,
        CronTrigger(day_of_week='mon-fri', hour=9, minute=37, timezone=NY_TZ),
        id='generate_and_route_signals',
        replace_existing=True,
    )

    scheduler.add_job(
        sync_positions_and_snapshot,
        CronTrigger(day_of_week='mon-fri', hour='9-16', minute='*/5', timezone=NY_TZ),
        id='sync_positions_and_snapshot',
        replace_existing=True,
    )

    scheduler.start()
    logger.info('Scheduler started with %d jobs', len(scheduler.get_jobs()))
