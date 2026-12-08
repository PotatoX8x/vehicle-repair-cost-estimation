import logging
from typing import TYPE_CHECKING

from rich.logging import RichHandler

if TYPE_CHECKING:
    from src.settings import LoggingSettings


def setup_logging(settings: "LoggingSettings") -> None:
    """Replace the root logger's handlers with one ``RichHandler`` set up by the
    ``logging`` block of ``settings.yaml``."""
    handler = RichHandler(
        rich_tracebacks=settings.rich_tracebacks,
        show_time=settings.show_time,
        show_level=settings.show_level,
        show_path=settings.show_path,
    )

    root = logging.getLogger()
    root.setLevel(settings.level.upper())
    root.handlers.clear()
    root.addHandler(handler)
