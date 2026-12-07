from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.orm import Session

from src.api.dependencies import current_user, get_services, get_session
from src.api.limiter import limit, limiter
from src.api.schemas import Credentials, NewAccount, UserRead
from src.auth.sessions import (
    COOKIE_NAME,
    AccountDisabled,
    AuthError,
    AuthSettings,
    EmailTaken,
    authenticate,
    end_session,
    register,
    start_session,
)
from src.container import AppServices
from src.db.models import User

router = APIRouter(prefix="/v1/auth", tags=["auth"])

_Services = Annotated[AppServices, Depends(get_services)]
_Session = Annotated[Session, Depends(get_session)]


def _sign_in(response: Response, session: Session, user: User, settings: AuthSettings) -> None:
    token = start_session(session, user, settings)
    session.commit()
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=settings.session_days * 86400,
        httponly=True,
        secure=settings.secure_cookie,
        samesite="lax",
    )


@router.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
    response_model=UserRead,
    summary="Create an account and sign in",
)
@limiter.limit(limit("auth"))
def register_user(
    request: Request, response: Response, body: NewAccount, services: _Services, session: _Session
) -> UserRead:
    settings = AuthSettings.from_config(services.config)
    try:
        user = register(session, body.email, body.password, settings)
        session.flush()
    except EmailTaken as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except AuthError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    _sign_in(response, session, user, settings)
    return UserRead(email=user.email)


@router.post("/login", response_model=UserRead, summary="Sign in")
@limiter.limit(limit("auth"))
def login(
    request: Request, response: Response, body: Credentials, services: _Services, session: _Session
) -> UserRead:
    settings = AuthSettings.from_config(services.config)
    try:
        user = authenticate(session, body.email, body.password, settings)
    except AccountDisabled as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
    except AuthError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(exc)) from exc
    _sign_in(response, session, user, settings)
    return UserRead(email=user.email)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, summary="Sign out")
def logout(request: Request, session: _Session) -> Response:
    token = request.cookies.get(COOKIE_NAME)
    if token:
        end_session(session, token)
        session.commit()
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(COOKIE_NAME, httponly=True, samesite="lax")
    return response


@router.get("/me", response_model=UserRead, summary="The signed-in account")
def me(user: Annotated[User, Depends(current_user)]) -> UserRead:
    return UserRead(email=user.email)
