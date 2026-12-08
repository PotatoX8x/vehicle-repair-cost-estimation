"""Sign-in sessions kept in the database.

The browser holds a random token in an HttpOnly cookie; the database holds
only its SHA-256, so a leaked table signs no one in. Signing out deletes the
row, which ends the session at once.
"""

import functools
import hashlib
import re
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from src.auth.passwords import hash_password, verify_password
from src.db.models import User, UserSession

COOKIE_NAME = "vrce_session"

_EMAIL = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


@dataclass(frozen=True)
class AuthSettings:
    """The ``auth`` block of ``settings.yaml``."""

    session_days: int = 7
    # Send the cookie over HTTPS only; off for http://localhost
    secure_cookie: bool = False
    # scrypt cost as log2 n; tests lower it to stay fast
    password_cost: int = 17

    @classmethod
    def from_config(cls, config: dict) -> "AuthSettings":
        block = config.get("auth") or {}
        return cls(
            session_days=int(block.get("session_days", cls.session_days)),
            secure_cookie=bool(block.get("secure_cookie", cls.secure_cookie)),
            password_cost=int(block.get("password_cost", cls.password_cost)),
        )


class AuthError(ValueError):
    """Sign-up or sign-in refused; the message is safe to show."""


class EmailTaken(AuthError):
    pass


class AccountDisabled(AuthError):
    pass


def _now() -> datetime:
    return datetime.now(UTC)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def normalise_email(email: str) -> str:
    email = email.strip().lower()
    if len(email) > 255 or not _EMAIL.fullmatch(email):
        raise AuthError("Enter a valid email address.")
    return email


def register(session: Session, email: str, password: str, settings: AuthSettings) -> User:
    """A new account; the caller commits."""
    email = normalise_email(email)
    if session.scalars(select(User).where(User.email == email)).first() is not None:
        raise EmailTaken("An account with this email already exists.")
    user = User(
        id=uuid.uuid4(),
        email=email,
        password_hash=hash_password(password, settings.password_cost),
    )
    session.add(user)
    return user


@functools.cache
def _stand_in_hash(cost: int) -> str:
    """A hash no password matches, made once per process and cost."""
    return hash_password(secrets.token_urlsafe(16), cost)


def authenticate(session: Session, email: str, password: str, settings: AuthSettings) -> User:
    try:
        email = normalise_email(email)
    except AuthError:
        email = ""
    user = session.scalars(select(User).where(User.email == email)).first()
    if user is None:
        # One hash, as for a known address, so the time taken does not tell
        # whether the address has an account
        verify_password(password, _stand_in_hash(settings.password_cost))
        raise AuthError("Wrong email or password.")
    if not verify_password(password, user.password_hash):
        raise AuthError("Wrong email or password.")
    if not user.is_active:
        raise AccountDisabled("This account is disabled.")
    return user


def start_session(session: Session, user: User, settings: AuthSettings) -> str:
    """A new session for ``user``; returns the cookie's token. The caller commits."""
    token = secrets.token_urlsafe(32)
    session.add(
        UserSession(
            token_hash=_token_hash(token),
            user_id=user.id,
            expires_at=_now() + timedelta(days=settings.session_days),
        )
    )
    return token


def user_for(session: Session, token: str) -> User | None:
    """The active user a live session token belongs to."""
    return session.scalars(
        select(User)
        .join(UserSession, UserSession.user_id == User.id)
        .where(UserSession.token_hash == _token_hash(token))
        .where(UserSession.expires_at > _now())
        .where(User.is_active)
    ).first()


def end_session(session: Session, token: str) -> None:
    """The caller commits."""
    session.execute(delete(UserSession).where(UserSession.token_hash == _token_hash(token)))


def purge_expired_sessions(session: Session) -> int:
    """The caller commits."""
    return session.execute(delete(UserSession).where(UserSession.expires_at <= _now())).rowcount
