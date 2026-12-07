"""What every language-model provider takes and returns.

Callers build an :class:`LLMRequest` and get an :class:`LLMReply`, whichever
provider serves it; a provider is any class with a ``name`` and a
``complete`` method, registered in :mod:`src.llm.registry`.
"""

import logging
from dataclasses import dataclass
from typing import Any, Protocol

from tenacity import (
    RetryCallState,
    Retrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)
from tenacity.wait import wait_base

from src.core import tracing

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """The provider gave no usable answer: not configured, unreachable, declined or cut off.

    Parameters
    ----------
    retryable : bool
        Whether the same request may succeed later: rate limited, overloaded,
        a server error, a timeout or no connection.
    retry_after : float, optional
        Seconds the provider asked to wait before trying again.
    """

    def __init__(
        self, message: str, retryable: bool = False, retry_after: float | None = None
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


@dataclass(frozen=True)
class LLMRequest:
    """One single-turn request.

    Parameters
    ----------
    system : str
        Instructions that hold for every request of the task.
    prompt : str
        The user message.
    schema : dict, optional
        JSON schema the reply must follow; the reply's ``data`` is then the
        parsed object.
    """

    system: str
    prompt: str
    schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class LLMReply:
    text: str
    data: Any
    provider: str
    # The model that answered, which a provider's fallback may change
    model: str
    input_tokens: int
    output_tokens: int


class LLMProvider(Protocol):
    name: str

    def complete(self, request: LLMRequest) -> LLMReply: ...


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float

    def cost(self, reply: LLMReply) -> float:
        return round(
            (reply.input_tokens * self.input + reply.output_tokens * self.output) / 1_000_000, 6
        )


@dataclass(frozen=True)
class Retry:
    """How :class:`LLMClient` retries errors a provider marks retryable.

    Parameters
    ----------
    attempts : int
        Requests in all, the first included.
    base_delay : float
        Seconds the first wait is drawn up to; each later wait doubles it.
    max_delay : float
        Longest wait in seconds, also for a wait the provider asks for.
    """

    attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 30.0


class WaitRetryAfter(wait_base):
    """Tenacity wait strategy: waits as ``fallback`` does, or longer when the
    failed request's :attr:`LLMError.retry_after` asks for it, never above
    ``max_delay``."""

    def __init__(self, fallback: wait_base, max_delay: float) -> None:
        self.fallback = fallback
        self.max_delay = max_delay

    def __call__(self, retry_state: RetryCallState) -> float:
        wait = self.fallback(retry_state)
        error = retry_state.outcome.exception() if retry_state.outcome else None
        asked = getattr(error, "retry_after", None)
        if asked:
            wait = max(wait, asked)
        return min(wait, self.max_delay)


def _retryable(error: BaseException) -> bool:
    return isinstance(error, LLMError) and error.retryable


@dataclass(frozen=True)
class LLMClient:
    """A provider set up for one task, with its retries and the price to record its spend.

    Each request is a span of the current trace (:mod:`src.core.tracing`),
    with the messages, the reply, the model, the tokens and the cost; a
    failed request is an errored span followed by its retry.
    """

    provider: LLMProvider
    price: Price | None = None
    retry: Retry = Retry()

    def complete(self, request: LLMRequest) -> LLMReply:
        retrying = Retrying(
            retry=retry_if_exception(_retryable),
            stop=stop_after_attempt(self.retry.attempts),
            wait=WaitRetryAfter(
                wait_random_exponential(
                    multiplier=self.retry.base_delay, max=self.retry.max_delay
                ),
                self.retry.max_delay,
            ),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        )
        return retrying(self._request, request)

    def _request(self, request: LLMRequest) -> LLMReply:
        messages = [
            {"role": "system", "content": request.system},
            {"role": "user", "content": request.prompt},
        ]
        with tracing.span(
            f"{self.provider.name} call",
            "CHAT_MODEL",
            inputs={"messages": messages},
            attributes={tracing.PROVIDER: self.provider.name},
        ) as span:
            reply = self.provider.complete(request)
            span.set_outputs(reply.data if reply.data is not None else reply.text)
            span.set_attributes(self._usage(reply))
        return reply

    def cost(self, reply: LLMReply) -> float | None:
        return None if self.price is None else self.price.cost(reply)

    def _usage(self, reply: LLMReply) -> dict[str, Any]:
        usage = {
            tracing.MODEL: reply.model,
            tracing.TOKEN_USAGE: {
                "input_tokens": reply.input_tokens,
                "output_tokens": reply.output_tokens,
                "total_tokens": reply.input_tokens + reply.output_tokens,
            },
        }
        if self.price is not None:
            spent_in = reply.input_tokens * self.price.input / 1_000_000
            spent_out = reply.output_tokens * self.price.output / 1_000_000
            usage[tracing.COST] = {
                "input_cost": spent_in,
                "output_cost": spent_out,
                "total_cost": spent_in + spent_out,
            }
        return usage
