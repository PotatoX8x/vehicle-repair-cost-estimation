import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.dependencies import current_user, get_services, get_session
from src.api.limiter import limit, limiter
from src.api.schemas import Credentials, NewAccount, PasswordCheck, UserRead
from src.auth.passwords import HashingBusy, verify_password
from src.auth.sessions import (
    COOKIE_NAME,
    AccountDisabled,
    AuthError,
    EmailTaken,
    authenticate,
    end_session,
    register,
    start_session,
)
from src.container import AppServices
from src.db.models import Assessment, User
from src.domain.status import AssessmentStatus
from src.retention import delete_account
from src.settings import AuthSettings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/auth", tags=["auth"])

# Seconds a client is asked to wait when every hashing turn is taken
BUSY_RETRY_AFTER = 5

_Services = Annotated[AppServices, Depends(get_services)]
_Session = Annotated[Session, Depends(get_session)]


def _busy(exc: HashingBusy) -> HTTPException:
    return HTTPException(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        str(exc),
        headers={"Retry-After": str(BUSY_RETRY_AFTER)},
    )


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
    settings = services.settings.auth
    try:
        user = register(session, body.email, body.password, settings)
        session.flush()
    except HashingBusy as exc:
        raise _busy(exc) from exc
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
    settings = services.settings.auth
    try:
        user = authenticate(session, body.email, body.password, settings)
    except HashingBusy as exc:
        raise _busy(exc) from exc
    except AccountDisabled as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
    except AuthError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(exc)) from exc
    _sign_in(response, session, user, settings)
    return UserRead(email=user.email)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, summary="Sign out")
@limiter.limit(limit("default"))
def logout(request: Request, session: _Session) -> Response:
    token = request.cookies.get(COOKIE_NAME)
    if token:
        end_session(session, token)
        session.commit()
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(COOKIE_NAME, httponly=True, samesite="lax")
    return response


@router.get("/me", response_model=UserRead, summary="The signed-in account")
@limiter.limit(limit("default"))
def me(request: Request, user: Annotated[User, Depends(current_user)]) -> UserRead:
    return UserRead(email=user.email)


@router.delete(
    "/account",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete the account with its assessments and photos",
)
@limiter.limit(limit("auth"))
def delete_own_account(
    request: Request,
    body: PasswordCheck,
    services: _Services,
    session: _Session,
    user: Annotated[User, Depends(current_user)],
) -> Response:
    """Needs the password again. Refused while an assessment is being processed."""
    try:
        correct = verify_password(body.password, user.password_hash)
    except HashingBusy as exc:
        raise _busy(exc) from exc
    if not correct:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Wrong password.")
    active = session.scalars(
        select(Assessment.id).where(
            Assessment.owner_id == user.id,
            Assessment.status.in_([AssessmentStatus.QUEUED, AssessmentStatus.RUNNING]),
        )
    ).first()
    if active is not None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "An assessment is still being processed; try again later."
        )
    try:
        delete_account(session, services.file_store, user)
    except Exception as exc:
        logger.exception("Could not delete account %s", user.id)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "File storage is unavailable."
        ) from exc
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(COOKIE_NAME, httponly=True, samesite="lax")
    return response
