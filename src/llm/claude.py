"""Claude models through the official Anthropic SDK."""

import json
import os
from typing import Any

from src.llm.base import LLMError, LLMReply, LLMRequest
from src.llm.registry import register_provider

# Lets the API re-run a declined request on another model within the same call
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Request timeout, conflict and rate limit; every 5xx (529 is overloaded) is retried too
RETRYABLE_STATUSES = (408, 409, 429)


def _retry_after(response: Any) -> float | None:
    """The wait in seconds a response's ``retry-after`` header asks for."""
    try:
        return float(response.headers["retry-after"])
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


@register_provider("anthropic")
class ClaudeProvider:
    """Sends a request to the Messages API.

    Parameters
    ----------
    model : str
        Model id, e.g. ``claude-sonnet-5-5``.
    api_key_env : str
        Environment variable that holds the API key.
    max_tokens : int
        Ceiling on the reply, thinking included.
    effort : str, optional
        ``low`` to ``max``; the model's own default when left out.
    fallbacks : str or list, optional
        Server-side fallbacks for a declined request: ``"default"`` routes by
        the reason it was declined, a list names the models.
    timeout : float
        Seconds per request.

    The SDK's own retries are off: :class:`~src.llm.base.LLMClient` retries
    whatever this provider marks retryable, as it does for every provider.
    """

    name = "anthropic"

    def __init__(
        self,
        model: str,
        api_key_env: str = "ANTHROPIC_API_KEY",
        max_tokens: int = 16000,
        effort: str | None = None,
        fallbacks: str | list[dict[str, Any]] | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self._api_key_env = api_key_env
        self._max_tokens = int(max_tokens)
        self._effort = effort
        self._fallbacks = fallbacks
        self._timeout = float(timeout)
        self._client = None

    def _connect(self) -> Any:
        if self._client is None:
            key = os.environ.get(self._api_key_env)
            if not key:
                raise LLMError(f"{self._api_key_env} is not set.")
            import anthropic

            self._client = anthropic.Anthropic(api_key=key, timeout=self._timeout, max_retries=0)
        return self._client

    def complete(self, request: LLMRequest) -> LLMReply:
        import anthropic

        client = self._connect()
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "system": request.system,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        output_config: dict[str, Any] = {}
        if self._effort:
            output_config["effort"] = self._effort
        if request.schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.schema}
        if output_config:
            params["output_config"] = output_config

        try:
            if self._fallbacks is None:
                message = client.messages.create(**params)
            else:
                message = client.beta.messages.create(
                    **params, betas=[FALLBACK_BETA], fallbacks=self._fallbacks
                )
        except anthropic.AuthenticationError as exc:
            raise LLMError(f"The API key in {self._api_key_env} was rejected.") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(
                f"The API answered {exc.status_code}: {exc.message}",
                retryable=exc.status_code in RETRYABLE_STATUSES or exc.status_code >= 500,
                retry_after=_retry_after(exc.response),
            ) from exc
        except anthropic.APITimeoutError as exc:
            raise LLMError(f"No answer within {self._timeout:g} s.", retryable=True) from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("The API could not be reached.", retryable=True) from exc

        if message.stop_reason == "refusal":
            raise LLMError("The model declined the request.")
        if message.stop_reason == "max_tokens":
            raise LLMError("The reply was cut off at max_tokens.")
        text = "".join(block.text for block in message.content if block.type == "text")
        data = None
        if request.schema is not None:
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise LLMError("The reply is not valid JSON.") from exc
        return LLMReply(
            text=text,
            data=data,
            provider=self.name,
            model=message.model,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
        )
