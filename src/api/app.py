"""FastAPI application factory.

Run with::

    uvicorn --factory src.api.app:create_app --reload
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from src.api.limiter import configure_limits, limiter
from src.api.routers import assessments, auth, health, reference
from src.container import AppServices, build_app_services
from src.core.config import load_config
from src.core.logging import setup_logging
from src.core.paths import detect_project_root

logger = logging.getLogger(__name__)


def create_app(services: AppServices | None = None) -> FastAPI:
    """Build the application.

    Parameters
    ----------
    services : AppServices, optional
        Prebuilt services; tests pass in-memory ones. Built from
        ``settings.yaml`` when omitted.
    """
    if services is None:
        config = load_config()
        setup_logging(config.get("logging", {}))
        services = build_app_services(config)

    api_config = services.config.get("api", {})
    configure_limits(services.config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        services.startup()
        logger.info("API started")
        yield
        services.engine.dispose()

    app = FastAPI(
        title=str(api_config.get("title", "Vehicle Repair Cost Estimation API")),
        version=str(api_config.get("version", "0.1.0")),
        lifespan=lifespan,
    )
    app.state.services = services

    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)

    origins = api_config.get("allowed_origins", "")
    if isinstance(origins, str):
        origins = [origin.strip() for origin in origins.split(",") if origin.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(Exception)
    async def on_unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    app.include_router(health.router, prefix="/api")
    app.include_router(auth.router, prefix="/api")
    app.include_router(assessments.router, prefix="/api")
    app.include_router(reference.router, prefix="/api")

    web_dir = detect_project_root() / "web"
    if (web_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=web_dir / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    async def index():
        index_html = web_dir / "index.html"
        if index_html.exists():
            return FileResponse(index_html, headers={"Cache-Control": "no-cache"})
        return JSONResponse({"service": "vehicle-repair-cost-estimation", "status": "ok"})

    return app
