"""Providers by name, and building one from a ``settings.yaml`` block.

A provider module registers its class with :func:`register_provider`; the
block's ``provider`` key picks it, and its other keys, except ``price`` and
``retry``, are the class's keyword arguments. Supporting another provider is
one more module imported in :mod:`src.llm`.
"""

from collections.abc import Callable
from typing import Any

from src.llm.base import LLMClient, LLMProvider, Price, Retry

PROVIDERS: dict[str, Callable[..., LLMProvider]] = {}


def register_provider(name: str) -> Callable[[type], type]:
    def register(cls: type) -> type:
        if name in PROVIDERS:
            raise ValueError(f"LLM provider '{name}' is registered twice.")
        cls.name = name
        PROVIDERS[name] = cls
        return cls

    return register


def build_llm(block: dict[str, Any] | None) -> LLMClient | None:
    """The client a task's settings describe, or ``None`` when it has none.

    Parameters
    ----------
    block : dict or None
        ``provider``, an optional ``price`` (``input`` and ``output`` in US
        dollars per million tokens), an optional ``retry`` (:class:`Retry`'s
        fields) and the provider's own options.
    """
    if not block:
        return None
    options = dict(block)
    name = options.pop("provider", None)
    if name not in PROVIDERS:
        known = ", ".join(sorted(PROVIDERS)) or "none"
        raise ValueError(f"Unknown LLM provider '{name}'. Known: {known}.")
    price = options.pop("price", None)
    retry = options.pop("retry", None) or {}
    return LLMClient(
        provider=PROVIDERS[name](**options),
        price=None if price is None else Price(float(price["input"]), float(price["output"])),
        retry=Retry(
            attempts=max(1, int(retry.get("attempts", 3))),
            base_delay=float(retry.get("base_delay", 1.0)),
            max_delay=float(retry.get("max_delay", 30.0)),
        ),
    )
