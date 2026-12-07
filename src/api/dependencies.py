from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from src.auth.sessions import COOKIE_NAME, user_for
from src.container import AppServices
from src.db.models import User


def get_services(request: Request) -> AppServices:
    return request.app.state.services


def get_session(request: Request) -> Iterator[Session]:
    with request.app.state.services.session_factory() as session:
        yield session


def current_user(request: Request, session: Annotated[Session, Depends(get_session)]) -> User:
    token = request.cookies.get(COOKIE_NAME)
    user = user_for(session, token) if token else None
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Sign in first.")
    return user
