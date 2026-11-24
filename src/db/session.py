from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.db.models import Base


def make_engine(url: str) -> Engine:
    """Create an engine for ``url``.

    In-memory SQLite (used by the tests) needs a single shared connection, or
    every new connection would see an empty database.
    """
    if url.startswith("sqlite") and ":memory:" in url:
        return create_engine(
            url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    return create_engine(url, pool_pre_ping=True)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create missing tables.

    Enough while the schema is young; switch to Alembic migrations before the
    first deployment that has data worth keeping.
    """
    Base.metadata.create_all(engine)
