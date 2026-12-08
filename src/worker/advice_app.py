"""Celery entry point for the advice worker: the recommendation, which waits
on the language model, the hourly purge of expired data, and failing runs that
stopped making progress.

Run with::

    celery -A src.worker.advice_app worker -Q advice -B --pool=prefork --concurrency=1

``-B`` runs the maintenance schedule in the same process; run one such worker only.
"""

import uuid

from src.container import build_advice_services
from src.core.config import load_config
from src.core.logging import setup_logging
from src.jobs.queue import ADVISE_TASK, PURGE_TASK, REAP_TASK, JobSettings, make_celery
from src.pipeline.stale import fail_stale
from src.retention import purge_expired
from src.worker.lazy import lazy

_config = load_config()
setup_logging(_config.get("logging", {}))

app = make_celery(_config["queue"]["broker_url"], JobSettings.from_config(_config))
app.conf.beat_schedule = {
    "purge": {"task": PURGE_TASK, "schedule": 3600.0},
    "reap": {"task": REAP_TASK, "schedule": 300.0},
}

get_services = lazy(lambda: build_advice_services(_config))


@app.task(name=ADVISE_TASK)
def advise(assessment_id: str) -> None:
    get_services().runner.run(uuid.UUID(assessment_id))


@app.task(name=PURGE_TASK)
def purge() -> None:
    services = get_services()
    purge_expired(services.session_factory, services.file_store, services.retention_days)


@app.task(name=REAP_TASK)
def reap() -> None:
    services = get_services()
    fail_stale(services.session_factory, services.jobs.stale_after)
