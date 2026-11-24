import logging
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import text

from src.api.dependencies import get_services
from src.api.schemas import HealthResponse
from src.container import AppServices

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(services: Annotated[AppServices, Depends(get_services)]) -> HealthResponse:
    """Liveness plus a database check. Unauthenticated, for orchestrators."""
    try:
        with services.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        database = "ok"
    except Exception:
        logger.warning("Health check: database unavailable", exc_info=True)
        database = "unavailable"
    return HealthResponse(
        status="ok" if database == "ok" else "degraded",
        version=str(services.config.get("api", {}).get("version", "unknown")),
        database=database,
    )
