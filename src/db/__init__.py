"""Database tables: the service's (:mod:`src.db.models`) and the cost catalogue's.

Both modules are imported here, so every table is on the shared metadata, which
Alembic and ``create_tables`` read and ``cost_lines`` refers to, whichever one
is imported first.
"""

from src.db import catalogue, models

__all__ = ["catalogue", "models"]
