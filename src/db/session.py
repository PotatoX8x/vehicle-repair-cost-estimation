from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.db.models import Base


def make_engine(url: str) -> Engine:
    """Create an engine for ``url``.

    In-memory SQLite (used by the tests) needs a single shared connection, or
    every new connection would see an empty database, and foreign keys turned
    on to cascade deletes as PostgreSQL does.
    """
    if url.startswith("sqlite") and ":memory:" in url:
        engine = create_engine(
            url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        event.listen(
            engine, "connect", lambda connection, _: connection.execute("PRAGMA foreign_keys=ON")
        )
        return engine
    return create_engine(url, pool_pre_ping=True)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def create_tables(engine: Engine) -> None:
    """Create every table straight from the models.

    For throwaway databases (the tests' in-memory SQLite); a real database is
    created and changed by the Alembic migrations.
    """
    Base.metadata.create_all(engine)
