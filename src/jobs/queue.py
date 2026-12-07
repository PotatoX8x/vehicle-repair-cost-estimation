"""How work is handed between processes: the API to the vision worker, and
the vision worker to the advice worker."""

import uuid
from typing import Protocol

from celery import Celery

# Task names shared by sender and consumer. Sending by name means the API never
# imports a worker module, and with it torch
RUN_ASSESSMENT_TASK = "assessments.run"
ADVISE_TASK = "assessments.advise"
PURGE_TASK = "maintenance.purge"

# Consumed by the advice worker; the vision worker takes Celery's default queue
ADVICE_QUEUE = "advice"


class JobQueue(Protocol):
    def enqueue(self, assessment_id: uuid.UUID) -> None: ...

    def ping(self) -> None:
        """Raise when the queue cannot be reached."""
        ...


def make_celery(broker_url: str) -> Celery:
    app = Celery("vrce", broker=broker_url)
    app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        task_ignore_result=True,
        # A job is acknowledged only once it finishes, so a worker that dies
        # mid-assessment does not lose it; one job at a time per process
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        broker_connection_retry_on_startup=True,
        task_routes={
            ADVISE_TASK: {"queue": ADVICE_QUEUE},
            PURGE_TASK: {"queue": ADVICE_QUEUE},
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
