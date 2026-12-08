from typing import Literal

from slowapi import Limiter
from slowapi.util import get_remote_address

from src.settings import RateLimits

# Set by create_app; read at request time, so routes can be declared before
# the settings are loaded
_limits = RateLimits()


def configure_limits(limits: RateLimits) -> None:
    global _limits
    _limits = limits


def limit(name: Literal["default", "create", "auth"]):
    """Callable resolving the named limit, the form slowapi accepts."""

    def resolve() -> str:
        return getattr(_limits, name)

    return resolve


# Every API route names its limit with @limiter.limit; slowapi's default limits
# and middleware cannot see routes of included routers, so none are used.
# Counters live where RATELIMIT_STORAGE_URL points (Redis under Compose, so every
# API process shares them), in process memory without it, and in memory while
# that store is down
limiter = Limiter(key_func=get_remote_address, in_memory_fallback_enabled=True)
