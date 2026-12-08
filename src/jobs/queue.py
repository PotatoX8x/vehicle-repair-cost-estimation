"""How work is handed between processes: the API to the vision worker, and
the vision worker to the advice worker."""

import uuid
from dataclasses import dataclass
from datetime import timedelta
from typing import Protocol

from celery import Celery

# Task names shared by sender and consumer. Sending by name means the API never
# imports a worker module, and with it torch
RUN_ASSESSMENT_TASK = "assessments.run"
ADVISE_TASK = "assessments.advise"
PURGE_TASK = "maintenance.purge"
REAP_TASK = "maintenance.reap"

# Consumed by the advice worker; the vision worker takes Celery's default queue
ADVICE_QUEUE = "advice"

# Time a job has after its soft limit to record the failure before it is killed
HARD_LIMIT_GRACE = 60


@dataclass(frozen=True)
class JobSettings:
    """The ``jobs`` block of ``settings.yaml``."""

    # Seconds one task may run: the vision stages, or the recommendation
    time_limit: int = 900
    # Deliveries of one job before its assessment is failed
    max_attempts: int = 3
    # Queued or running assessments unchanged for this long are failed
    stale_after_minutes: int = 30

    def __post_init__(self) -> None:
        if self.time_limit <= 0 or self.max_attempts < 1:
            raise ValueError("jobs.time_limit and jobs.max_attempts must be positive.")
        if self.stale_after.total_seconds() <= self.time_limit + HARD_LIMIT_GRACE:
            raise ValueError(
                "jobs.stale_after_minutes must exceed jobs.time_limit, "
                "or runs still within their limit would be failed."
            )

    @property
    def stale_after(self) -> timedelta:
        return timedelta(minutes=self.stale_after_minutes)

    @classmethod
    def from_config(cls, config: dict) -> "JobSettings":
        block = config.get("jobs") or {}
        return cls(
            time_limit=int(block.get("time_limit", cls.time_limit)),
            max_attempts=int(block.get("max_attempts", cls.max_attempts)),
            stale_after_minutes=int(block.get("stale_after_minutes", cls.stale_after_minutes)),
        )


class JobQueue(Protocol):
    def enqueue(self, assessment_id: uuid.UUID) -> None: ...

    def ping(self) -> None:
        """Raise when the queue cannot be reached."""
        ...


def make_celery(broker_url: str, jobs: JobSettings | None = None) -> Celery:
    """The Celery app; ``jobs`` sets the time limits a worker applies."""
    jobs = jobs or JobSettings()
    app = Celery("vrce", broker=broker_url)
    app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        task_ignore_result=True,
        # A job is acknowledged only once it finishes, so a worker that dies
        # mid-assessment does not lose it; one job at a time per process
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        # A pool child killed mid-job (out of memory, the hard time limit) fails
        # its job instead of putting it back, so one bad photo is not retried
        # forever. A worker that dies whole is covered by jobs.max_attempts
        task_reject_on_worker_lost=False,
        # Enforced by the prefork pool only. The soft limit raises inside the
        # job, which fails the assessment; the hard one kills the pool child
        task_soft_time_limit=jobs.time_limit,
        task_time_limit=jobs.time_limit + HARD_LIMIT_GRACE,
        # Redis hands an unacknowledged job to another worker after this many
        # seconds, so it must outlast the longest run
        broker_transport_options={
            "visibility_timeout": max(3600, 2 * (jobs.time_limit + HARD_LIMIT_GRACE))
        },
        broker_connection_retry_on_startup=True,
        task_routes={
            ADVISE_TASK: {"queue": ADVICE_QUEUE},
            PURGE_TASK: {"queue": ADVICE_QUEUE},
            REAP_TASK: {"queue": ADVICE_QUEUE},
        },
    )
    return app


class CeleryJobQueue:
    def __init__(self, broker_url: str, task: str = RUN_ASSESSMENT_TASK) -> None:
        self._celery = make_celery(broker_url)
        self._task = task

    def enqueue(self, assessment_id: uuid.UUID) -> None:
        self._celery.send_task(self._task, args=[str(assessment_id)])

    def ping(self, timeout: float = 3.0) -> None:
        with self._celery.connection_for_write() as connection:
            connection.ensure_connection(max_retries=1, interval_start=0, timeout=timeout)
