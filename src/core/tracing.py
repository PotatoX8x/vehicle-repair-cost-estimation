"""MLflow tracing of the work the worker does: an assessment, its stages, the
recommendation and its language-model calls.

Off until :func:`setup_tracing` gets a ``tracing`` block from
``settings.yaml``; until then :func:`span` hands out a span that records
nothing, and MLflow is never imported. Traces are sent in the background, so
a tracking server that is down loses traces, not assessments.
"""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.settings import TracingSettings

logger = logging.getLogger(__name__)

# Outputs larger than this, as JSON, are replaced by their keys and size
MAX_OUTPUT_CHARS = 20_000

# Span attributes the MLflow UI reads for a model call's model, tokens and cost
MODEL = "mlflow.llm.model"
PROVIDER = "mlflow.llm.provider"
TOKEN_USAGE = "mlflow.chat.tokenUsage"
COST = "mlflow.llm.cost"

# Process-wide, as MLflow's own tracking state is
_enabled = False


class _Unrecorded:
    """Stands in for an MLflow span while tracing is off."""

    def set_inputs(self, inputs: Any) -> None:
        pass

    def set_outputs(self, outputs: Any) -> None:
        pass

    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        pass


def setup_tracing(settings: "TracingSettings | None") -> bool:
    """Send traces to the tracking server the settings name; whether tracing is on."""
    global _enabled
    if settings is None:
        return False
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.tracking_uri)
        mlflow.set_experiment(settings.experiment)
    except Exception:
        logger.warning(
            "MLflow tracing is off: %s unreachable", settings.tracking_uri, exc_info=True
        )
        return False
    _enabled = True
    logger.info("Tracing to MLflow at %s", settings.tracking_uri)
    return True


def enabled() -> bool:
    return _enabled


@contextmanager
def span(
    name: str,
    kind: str = "CHAIN",
    inputs: Any = None,
    attributes: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """A span inside the current trace, or the root of a new one.

    Parameters
    ----------
    kind : str
        MLflow span type: ``CHAIN``, ``TASK``, ``AGENT``, ``CHAT_MODEL``,
        ``GUARDRAIL``.
    """
    if not _enabled:
        yield _Unrecorded()
        return
    import mlflow

    with mlflow.start_span(name=name, span_type=kind, attributes=attributes) as live:
        if inputs is not None:
            live.set_inputs(inputs)
        yield live


def tag_trace(tags: dict[str, str]) -> None:
    """Tags on the trace the current span belongs to, to find it by in the MLflow UI."""
    if _enabled:
        import mlflow

        mlflow.update_current_trace(tags=tags)


def preview(output: Any) -> Any:
    """``output`` as it is if it is small, else its keys and size."""
    try:
        text = json.dumps(output, default=str)
    except (TypeError, ValueError):
        return {"unserialisable": type(output).__name__}
    if len(text) <= MAX_OUTPUT_CHARS:
        return output
    keys = sorted(output) if isinstance(output, dict) else None
    items = len(output) if isinstance(output, list) else None
    return {"truncated": True, "chars": len(text), "keys": keys, "items": items}
