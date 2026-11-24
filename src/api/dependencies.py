from collections.abc import Iterator

from fastapi import Request
from sqlalchemy.orm import Session

from src.container import AppServices


def get_services(request: Request) -> AppServices:
    return request.app.state.services


def get_session(request: Request) -> Iterator[Session]:
    with request.app.state.services.session_factory() as session:
        yield session
