from slowapi import Limiter
from slowapi.util import get_remote_address

DEFAULT_LIMITS = {
    # Every API route without a limit of its own, per address. A result page polls
    # every 1.2 s and loads up to 30 photos, so a user with two tabs open
    # stays under it
    "default": "300/minute",
    "create": "10/minute",
    # Sign-up and sign-in, per address: slows down password guessing
    "auth": "10/minute",
}

# Filled from the config by create_app; read at request time, so routes can
# be declared before the configuration is loaded
_limits: dict[str, str] = dict(DEFAULT_LIMITS)


def configure_limits(config: dict) -> None:
    _limits.clear()
    _limits.update(DEFAULT_LIMITS)
    configured = config.get("api", {}).get("rate_limit", {}) or {}
    _limits.update({name: str(value) for name, value in configured.items()})


def limit(name: str):
    """Callable resolving the named limit, the form slowapi accepts."""

    def resolve() -> str:
        return _limits.get(name, _limits["default"])

    return resolve


# Every API route names its limit with @limiter.limit; slowapi's default limits
# and middleware cannot see routes of included routers, so none are used.
# Counters live where RATELIMIT_STORAGE_URL points (Redis under Compose, so every
# API process shares them), in process memory without it, and in memory while
# that store is down
limiter = Limiter(key_func=get_remote_address, in_memory_fallback_enabled=True)
