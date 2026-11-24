"""Celery entry point for the worker.

Run with::

    celery -A src.worker.celery_app worker --loglevel=info --pool=solo

``--pool=solo`` runs jobs in the main process: one model in memory, and it
also works on Windows, where Celery's default prefork pool does not.
"""

import logging
import threading
import uuid

from src.container import WorkerServices, build_worker_services
from src.core.config import load_config
from src.core.logging import setup_logging
from src.jobs.queue import RUN_ASSESSMENT_TASK, make_celery

logger = logging.getLogger(__name__)

_config = load_config()
setup_logging(_config.get("logging", {}))

app = make_celery(_config["queue"]["broker_url"])

_services: WorkerServices | None = None
_lock = threading.Lock()


def get_services() -> WorkerServices:
    """Build the worker services, and load the model, on the first job."""
    global _services
    if _services is None:
        with _lock:
            if _services is None:
                _services = build_worker_services(_config)
    return _services


@app.task(name=RUN_ASSESSMENT_TASK)
def run_assessment(assessment_id: str) -> None:
    get_services().runner.run(uuid.UUID(assessment_id))
