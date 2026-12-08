"""Celery entry point for the vision worker: photos through the cost estimate.

Run with::

    celery -A src.worker.celery_app worker --loglevel=info --pool=prefork --concurrency=1

One pool child runs the jobs and loads the models on its first one; the parent
enforces ``jobs.time_limit`` and replaces a child that dies. Windows has no
prefork pool: there ``--pool=solo`` runs jobs in the main process, without
time limits. The recommendation is queued for the advice worker
(:mod:`src.worker.advice_app`).
"""

import uuid

from src.container import build_worker_services
from src.core.logging import setup_logging
from src.jobs.queue import RUN_ASSESSMENT_TASK, make_celery
from src.settings import load_settings
from src.worker.lazy import lazy

# Celery's -A imports this module and takes its app, so the settings are read
# and logging is set up on import
_settings = load_settings()
setup_logging(_settings.logging)

app = make_celery(_settings.queue.broker_url, _settings.jobs)

# Built, and the models loaded, on the first job
get_services = lazy(lambda: build_worker_services(_settings))


@app.task(name=RUN_ASSESSMENT_TASK)
def run_assessment(assessment_id: str) -> None:
    get_services().runner.run(uuid.UUID(assessment_id))
