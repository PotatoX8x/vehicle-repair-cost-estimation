import io
import uuid

import numpy as np
import pytest
from PIL import Image

from src.container import AppServices
from src.db.session import create_tables, make_engine, make_session_factory
from src.storage.file_store import InMemoryFileStore

TEST_CONFIG = {
    "api": {
        "title": "Test API",
        "version": "9.9.9",
        "allowed_origins": "http://localhost:8000",
        "max_upload_mb": 1,
        "max_photos": 3,
        "max_megapixels": 1,
        # High enough that ordinary tests never trip it
        "rate_limit": {"default": "1000/minute", "create": "1000/minute"},
    },
    "vision": {
        "parts": {"classes": [{"model": "bumper", "name": "Bumper", "color": [255, 140, 0]}]}
    },
    "logging": {"level": "warning"},
}


class RecordingQueue:
    """Job queue that remembers what was queued instead of sending it."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.queued: list[uuid.UUID] = []

    def enqueue(self, assessment_id: uuid.UUID) -> None:
        self.ping()
        self.queued.append(assessment_id)

    def ping(self) -> None:
        if self.fail:
            raise ConnectionError("broker down")


def make_services(queue: RecordingQueue | None = None) -> AppServices:
    engine = make_engine("sqlite:///:memory:")
    create_tables(engine)
    return AppServices(
        config={key: dict(value) for key, value in TEST_CONFIG.items()},
        engine=engine,
        session_factory=make_session_factory(engine),
        file_store=InMemoryFileStore(),
        job_queue=queue if queue is not None else RecordingQueue(),
    )


def image_bytes(fmt: str = "JPEG", width: int = 32, height: int = 24) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.full((height, width, 3), 120, dtype=np.uint8)).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def services() -> AppServices:
    return make_services()


@pytest.fixture
def client(services):
    from fastapi.testclient import TestClient

    from src.api.app import create_app
    from src.api.limiter import limiter

    # slowapi keeps its counters in process memory, so they outlive a test
    storage = getattr(limiter, "_storage", None)
    if hasattr(storage, "reset"):
        storage.reset()

    with TestClient(create_app(services)) as test_client:
        yield test_client
