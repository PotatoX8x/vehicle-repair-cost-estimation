"""Celery entry point for the vision worker: photos through the cost estimate.

Run with::

    celery -A src.worker.celery_app worker --loglevel=info --pool=solo

``--pool=solo`` runs jobs in the main process: one model in memory, and it
also works on Windows, where Celery's default prefork pool does not. The
recommendation is queued for the advice worker (:mod:`src.worker.advice_app`).
"""

import uuid

from src.container import build_worker_services
from src.core.config import load_config
from src.core.logging import setup_logging
from src.jobs.queue import RUN_ASSESSMENT_TASK, make_celery
from src.worker.lazy import lazy

_config = load_config()
setup_logging(_config.get("logging", {}))

app = make_celery(_config["queue"]["broker_url"])

# Built, and the models loaded, on the first job
get_services = lazy(lambda: build_worker_services(_config))


@app.task(name=RUN_ASSESSMENT_TASK)
def run_assessment(assessment_id: str) -> None:
    get_services().runner.run(uuid.UUID(assessment_id))
