import logging
from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import text

from src.api.dependencies import get_services
from src.api.schemas import HealthResponse
from src.container import AppServices

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


def _check(name: str, probe: Callable[[], object]) -> str:
    try:
        probe()
    except Exception:
        logger.warning("Health check: %s unavailable", name, exc_info=True)
        return "unavailable"
    return "ok"


def _database(services: AppServices) -> None:
    with services.engine.connect() as connection:
        connection.execute(text("SELECT 1"))


# Not rate limited: orchestrators poll it, and a limited answer would read as an outage
@router.get("/health", response_model=HealthResponse)
def health(services: Annotated[AppServices, Depends(get_services)]) -> HealthResponse:
    """The API and every service it depends on. Unauthenticated, for orchestrators."""
    checks = {
        "database": _check("database", lambda: _database(services)),
        "queue": _check("queue", services.job_queue.ping),
        "storage": _check("storage", services.file_store.ping),
    }
    return HealthResponse(
        status="ok" if set(checks.values()) == {"ok"} else "degraded",
        version=str(services.config.get("api", {}).get("version", "unknown")),
        **checks,
    )
