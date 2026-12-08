"""Celery entry point for the advice worker: the recommendation, which waits
on the language model, the hourly purge of expired data, and failing runs that
stopped making progress.

Run with::

    celery -A src.worker.advice_app worker -Q advice -B --pool=prefork --concurrency=1

``-B`` runs the maintenance schedule in the same process; run one such worker only.
"""

import uuid

from src.container import build_advice_services
from src.core.logging import setup_logging
from src.jobs.queue import ADVISE_TASK, PURGE_TASK, REAP_TASK, make_celery
from src.pipeline.stale import fail_stale
from src.retention import purge_expired
from src.settings import load_settings
from src.worker.lazy import lazy

# Celery's -A imports this module and takes its app, so the settings are read
# and logging is set up on import
_settings = load_settings()
setup_logging(_settings.logging)

app = make_celery(_settings.queue.broker_url, _settings.jobs)
app.conf.beat_schedule = {
    "purge": {"task": PURGE_TASK, "schedule": 3600.0},
    "reap": {"task": REAP_TASK, "schedule": 300.0},
}

get_services = lazy(lambda: build_advice_services(_settings))


@app.task(name=ADVISE_TASK)
def advise(assessment_id: str) -> None:
    get_services().runner.run(uuid.UUID(assessment_id))


@app.task(name=PURGE_TASK)
def purge() -> None:
    services = get_services()
    retention = services.settings.retention
    purge_expired(
        services.session_factory, services.file_store, retention.days if retention else None
    )


@app.task(name=REAP_TASK)
def reap() -> None:
    services = get_services()
    fail_stale(services.session_factory, services.settings.jobs.stale_after)
