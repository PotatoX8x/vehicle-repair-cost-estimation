"""Alembic environment: the database from settings.yaml, the schema from the models."""

from alembic import context
from sqlalchemy import create_engine, pool

from src.db.models import Base

target_metadata = Base.metadata


def database_url() -> str:
    """``database_url`` set on the Alembic config by a caller, or settings.yaml's."""
    url = context.config.attributes.get("database_url")
    if url:
        return url
    from src.core.config import load_config

    return load_config()["database"]["url"]


def run_migrations_offline() -> None:
    context.configure(
        url=database_url(),
        target_metadata=target_metadata,
        compare_server_default=True,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_server_default=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
