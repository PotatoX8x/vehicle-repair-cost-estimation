import io
import uuid

import numpy as np
import pytest
from PIL import Image

from src.container import AppServices
from src.db.models import User
from src.db.session import create_tables, make_engine, make_session_factory
from src.settings import Settings
from src.storage.file_store import InMemoryFileStore

TEST_SETTINGS = Settings.model_validate({
    "api": {
        "title": "Test API",
        "version": "9.9.9",
        "allowed_origins": "http://localhost:8000",
        "max_upload_mb": 1,
        "max_photos": 3,
        "max_megapixels": 1,
        # High enough that ordinary tests never trip it
        "rate_limit": {"default": "1000/minute", "create": "1000/minute", "auth": "1000/minute"},
    },
    # Cheap hashes keep the tests fast
    "auth": {"password_cost": 4},
    # Replaced by in-memory stand-ins
    "database": {"url": "sqlite:///:memory:"},
    "storage": {
        "endpoint_url": "memory://", "bucket": "test", "access_key": "-", "secret_key": "-"
    },
    "queue": {"broker_url": "memory://"},
    "vision": {
        "parts": {
            "weights": "parts.pt",
            "classes": [
                {"model": "bumper", "name": "Bumper", "kind": "bumper", "color": [255, 140, 0]}
            ],
        }
    },
    "logging": {"level": "warning"},
})


def new_owner(session) -> uuid.UUID:
    """A user to own an assessment made outside the API; the caller commits."""
    user = User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@example.com", password_hash="-")
    session.add(user)
    session.flush()
    return user.id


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
        settings=TEST_SETTINGS,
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


PASSWORD = "correct horse battery"


def sign_up(client, email: str = "owner@example.com", password: str = PASSWORD):
    return client.post("/api/v1/auth/register", json={"email": email, "password": password})


@pytest.fixture
def app(services):
    from src.api.app import create_app
    from src.api.limiter import limiter

    # slowapi keeps its counters in process memory, so they outlive a test
    storage = getattr(limiter, "_storage", None)
    if hasattr(storage, "reset"):
        storage.reset()

    return create_app(services)


@pytest.fixture
def anonymous(app):
    """A client that has not signed in."""
    from fastapi.testclient import TestClient

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def client(anonymous):
    """A client signed in to a new account."""
    assert sign_up(anonymous).status_code == 201
    return anonymous
