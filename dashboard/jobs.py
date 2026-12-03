"""
Run research commands (evaluate_model, run_sma_backtest, run_backtest) from
the dashboard without blocking the request.

A Job row is created, then the command is handed to the in-process
APScheduler (a one-off job in a memory store) or, if the scheduler is not
running, to a plain background thread. The command itself runs as a child
process (`python manage.py <command> ...`) so a crash or a long run never
takes the web server down, and its output is kept as a short tail on the Job.

Safeguards:
  - Only the commands in COMMANDS can run, with arguments built from
    validated form fields (no shell).
  - None of them place orders: they read data, backtest, and write a
    BacktestRun row or a reports/eval_*.json file.
  - One job of each kind at a time.
  - The runner bumps heartbeat_at every few seconds. A queued or running job
    whose heartbeat stops (server restart, crash) is marked failed.
"""
import collections
import logging
import os
import re
import subprocess
import sys
import threading
from datetime import timedelta

from django.conf import settings
from django.db import close_old_connections, transaction
from django.db.models import Q
from django.urls import reverse
from django.utils import timezone

from .models import Job

logger = logging.getLogger(__name__)

# Commands the dashboard may start. Nothing here may place orders.
COMMANDS = {k.value for k in Job.Kind}

LOG_TAIL_LINES = 200
HEARTBEAT_SECONDS = 3
# No heartbeat for this long means the runner is gone.
STALE_AFTER = timedelta(seconds=60)
# Hard cap so a stuck download cannot hold the slot forever.
MAX_RUNTIME = timedelta(hours=6)

_BACKTEST_SAVED = re.compile(r'BacktestRun saved: ([0-9a-f-]{36})')
_REPORT_SAVED = re.compile(r'Report: .*eval_\d{8}_\d{6}\.json')

_submit_lock = threading.Lock()


class JobBusy(Exception):
    """A job of the same kind is already queued or running."""

    def __init__(self, job: Job):
        super().__init__(f'{job.get_kind_display()} is already {job.status}.')
        self.job = job


def mark_orphans() -> int:
    """
    Fail queued/running jobs whose runner has stopped: no heartbeat for
    STALE_AFTER, or never picked up. Works across server processes, so a
    restart or a second worker never fails a job that is still alive.
    """
    cutoff = timezone.now() - STALE_AFTER
    qs = Job.objects.filter(status__in=Job.ACTIVE).filter(
        Q(heartbeat_at__lt=cutoff) | Q(heartbeat_at__isnull=True, created_at__lt=cutoff)
    )
    return qs.update(
        status=Job.Status.FAILED,
        finished_at=timezone.now(),
        error='The server stopped before this job finished. Run it again.',
    )


def submit(kind: str, args: list[str], user=None) -> Job:
    """Create a Job and start it in the background. Raises JobBusy."""
    if kind not in COMMANDS:
        raise ValueError(f'Unknown command: {kind}')
    if not all(isinstance(a, str) for a in args):
        raise ValueError('Arguments must be strings')

    with _submit_lock:
        mark_orphans()
        busy = Job.objects.filter(kind=kind, status__in=Job.ACTIVE).first()
        if busy:
            raise JobBusy(busy)
        job = Job.objects.create(
            kind=kind, args=args, requested_by=user if user and user.is_authenticated else None,
        )
    # Start only once the row is visible to the runner's own DB connection.
    transaction.on_commit(lambda: _dispatch(job.pk))
    return job


def _dispatch(job_id: int) -> None:
    from config.scheduler import MANUAL_JOBSTORE, get_scheduler

    scheduler = get_scheduler()
    if scheduler.running:
        scheduler.add_job(
            run_job, 'date', args=[job_id], id=f'dashboard_job_{job_id}',
            jobstore=MANUAL_JOBSTORE, misfire_grace_time=None, replace_existing=True,
        )
    else:
        threading.Thread(target=run_job, args=[job_id], daemon=True,
                         name=f'dashboard-job-{job_id}').start()


def _command(job: Job) -> list[str]:
    return [sys.executable, '-u', 'manage.py', job.kind, *job.args]


def _result_url(kind: str, output: str) -> str:
    m = _BACKTEST_SAVED.search(output)
    if m:
        return reverse('dashboard:backtest_detail', args=[m.group(1)])
    if kind == Job.Kind.EVALUATE_MODEL and _REPORT_SAVED.search(output):
        return reverse('dashboard:backtests') + '#eval-title'
    return ''


def run_job(job_id: int) -> None:
    """Run one Job's command to completion. Called on a worker thread."""
    close_old_connections()
    try:
        _run(job_id)
    except Exception as exc:  # never leave a job stuck as running
        logger.exception('Dashboard job %s crashed', job_id)
        Job.objects.filter(pk=job_id, status__in=Job.ACTIVE).update(
            status=Job.Status.FAILED, finished_at=timezone.now(),
            error=f'Runner error: {exc}'[:300],
        )
    finally:
        close_old_connections()


def _run(job_id: int) -> None:
    job = Job.objects.get(pk=job_id)
    if job.status != Job.Status.QUEUED:
        return

    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONIOENCODING': 'utf-8'}
    proc = subprocess.Popen(
        _command(job), cwd=str(settings.BASE_DIR), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding='utf-8', errors='replace', bufsize=1,
    )
    now = timezone.now()
    job.status, job.started_at, job.heartbeat_at, job.pid = Job.Status.RUNNING, now, now, proc.pid
    job.save(update_fields=['status', 'started_at', 'heartbeat_at', 'pid'])

    tail: collections.deque[str] = collections.deque(maxlen=LOG_TAIL_LINES)
    full_markers: list[str] = []  # result lines, kept even if they scroll out of the tail

    def reader():
        for line in proc.stdout:
            line = line.rstrip('\n')
            tail.append(line)
            if _BACKTEST_SAVED.search(line) or _REPORT_SAVED.search(line):
                full_markers.append(line)

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    timed_out = False
    while True:
        try:
            proc.wait(timeout=HEARTBEAT_SECONDS)
            break
        except subprocess.TimeoutExpired:
            pass
        if timezone.now() - job.started_at > MAX_RUNTIME:
            proc.kill()
            timed_out = True
            proc.wait()
            break
        Job.objects.filter(pk=job.pk).update(heartbeat_at=timezone.now(), log_tail='\n'.join(tail))

    t.join(timeout=5)
    output = '\n'.join(tail)
    job.returncode = proc.returncode
    job.log_tail = output
    job.finished_at = job.heartbeat_at = timezone.now()
    job.result_url = _result_url(job.kind, '\n'.join(full_markers))
    if timed_out:
        job.status = Job.Status.FAILED
        job.error = f'Stopped after {MAX_RUNTIME}.'
    elif proc.returncode == 0 and job.result_url:
        job.status = Job.Status.DONE
    else:
        # Some commands print an error and exit 0 (e.g. "SPY download failed.
        # Aborting."), so no saved result counts as a failure too.
        job.status = Job.Status.FAILED
        last = next((ln for ln in reversed(tail) if ln.strip()), '')
        if proc.returncode == 0:
            job.error = f'Finished without saving a result. Last line: {last}'[:300]
        else:
            job.error = (last or f'Exit code {proc.returncode}')[:300]
    job.save()
