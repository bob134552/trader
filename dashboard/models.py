from django.conf import settings
from django.db import models


class Job(models.Model):
    """
    One run of a whitelisted management command started from the dashboard.

    The command runs as a child process; its output is kept as a short tail.
    None of the allowed commands place orders (see dashboard/jobs.py).
    """

    class Kind(models.TextChoices):
        EVALUATE_MODEL = 'evaluate_model', 'Evaluate model'
        SMA_BACKTEST = 'run_sma_backtest', 'SMA backtest'
        LGBM_BACKTEST = 'run_backtest', 'LightGBM backtest'

    class Status(models.TextChoices):
        QUEUED = 'queued', 'Queued'
        RUNNING = 'running', 'Running'
        DONE = 'done', 'Done'
        FAILED = 'failed', 'Failed'

    ACTIVE = (Status.QUEUED, Status.RUNNING)

    kind = models.CharField(max_length=32, choices=Kind.choices)
    args = models.JSONField(default=list, blank=True)
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.QUEUED)
    requested_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL,
    )
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    # Bumped every few seconds while the runner is alive, so a job left behind
    # by a server restart can be spotted and marked failed.
    heartbeat_at = models.DateTimeField(null=True, blank=True)
    pid = models.IntegerField(null=True, blank=True)
    returncode = models.IntegerField(null=True, blank=True)
    log_tail = models.TextField(blank=True)
    result_url = models.CharField(max_length=200, blank=True)
    error = models.CharField(max_length=300, blank=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'{self.get_kind_display()} #{self.pk} ({self.status})'

    @property
    def is_active(self) -> bool:
        return self.status in self.ACTIVE

    @property
    def command_line(self) -> str:
        return ' '.join(['python manage.py', self.kind, *self.args])

    @property
    def duration_seconds(self) -> int | None:
        if not self.started_at:
            return None
        from django.utils import timezone
        end = self.finished_at or timezone.now()
        return int((end - self.started_at).total_seconds())
