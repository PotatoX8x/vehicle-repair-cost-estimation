"""Providers by name, and building one from a ``settings.yaml`` block.

A provider module registers its class with :func:`register_provider`; the
task's ``provider`` picks it, and its other keys, except ``price`` and
``retry``, are the class's keyword arguments. Supporting another provider is
one more module imported in :mod:`src.llm`.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

from src.llm.base import LLMClient, LLMProvider

if TYPE_CHECKING:
    from src.settings import LlmTask

PROVIDERS: dict[str, Callable[..., LLMProvider]] = {}


def register_provider(name: str) -> Callable[[type], type]:
    def register(cls: type) -> type:
        if name in PROVIDERS:
            raise ValueError(f"LLM provider '{name}' is registered twice.")
        cls.name = name
        PROVIDERS[name] = cls
        return cls

    return register


def build_llm(task: "LlmTask | None") -> LLMClient | None:
    """The client a task's settings describe, or ``None`` when it has none."""
    if task is None:
        return None
    if task.provider not in PROVIDERS:
        known = ", ".join(sorted(PROVIDERS)) or "none"
        raise ValueError(f"Unknown LLM provider '{task.provider}'. Known: {known}.")
    return LLMClient(
        provider=PROVIDERS[task.provider](**task.options),
        price=task.price,
        retry=task.retry,
    )
