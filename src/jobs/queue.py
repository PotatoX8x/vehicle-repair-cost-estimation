"""How the API hands an assessment to the worker."""

import uuid
from typing import Protocol

from celery import Celery

# Task name shared by the API (sender) and the worker (consumer). Sending by
# name means the API never imports the worker module, and with it torch
RUN_ASSESSMENT_TASK = "assessments.run"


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
    )
    return app


class CeleryJobQueue:
    def __init__(self, broker_url: str) -> None:
        self._celery = make_celery(broker_url)

    def enqueue(self, assessment_id: uuid.UUID) -> None:
        self._celery.send_task(RUN_ASSESSMENT_TASK, args=[str(assessment_id)])

    def ping(self, timeout: float = 3.0) -> None:
        with self._celery.connection_for_write() as connection:
            connection.ensure_connection(max_retries=1, interval_start=0, timeout=timeout)
