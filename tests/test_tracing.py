import json

from src.core import tracing
from src.llm import LLMClient, LLMReply, Price


class Provider:
    name = "fake"


def test_without_settings_tracing_stays_off_and_spans_record_nothing():
    assert tracing.setup_tracing(None) is False
    assert not tracing.enabled()

    with tracing.span("stage", "TASK", inputs={"a": 1}) as span:
        span.set_outputs({"b": 2})
        span.set_attributes({"c": 3})


def test_a_large_output_is_previewed_by_its_keys_and_size():
    small = {"verdict": "caution"}
    large = {"parts": ["x" * 100] * 500, "photos": 3}

    assert tracing.preview(small) == small
    assert tracing.preview(large) == {
        "truncated": True,
        "chars": len(json.dumps(large)),
        "keys": ["parts", "photos"],
        "items": None,
    }


def test_a_model_call_span_carries_its_model_tokens_and_cost_as_mlflow_reads_them():
    client = LLMClient(Provider(), Price(2.0, 10.0))
    reply = LLMReply("{}", {}, "fake", "fake-1", 1000, 200)

    usage = client._usage(reply)

    assert usage[tracing.MODEL] == "fake-1"
    assert usage[tracing.TOKEN_USAGE] == {
        "input_tokens": 1000,
        "output_tokens": 200,
        "total_tokens": 1200,
    }
    assert usage[tracing.COST] == {"input_cost": 0.002, "output_cost": 0.002, "total_cost": 0.004}
