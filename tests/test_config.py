import pytest

from src.core.config import _expand


def test_placeholder_uses_the_environment(monkeypatch):
    monkeypatch.setenv("SOME_VAR", "resolved")

    assert _expand("key: ${SOME_VAR}") == "key: resolved"


def test_placeholder_falls_back_to_the_inline_default(monkeypatch):
    monkeypatch.delenv("SOME_VAR", raising=False)

    assert _expand("key: ${SOME_VAR:-fallback}") == "key: fallback"


def test_set_variable_beats_the_default(monkeypatch):
    monkeypatch.setenv("SOME_VAR", "from-env")

    assert _expand("key: ${SOME_VAR:-fallback}") == "key: from-env"


def test_empty_default_resolves_to_empty(monkeypatch):
    monkeypatch.delenv("SOME_VAR", raising=False)

    assert _expand("key: ${SOME_VAR:-}") == "key: "


def test_unset_variable_without_default_is_left_alone(monkeypatch):
    """Left visible on purpose, so it surfaces as an error at first use."""
    monkeypatch.delenv("SOME_VAR", raising=False)

    assert _expand("key: ${SOME_VAR}") == "key: ${SOME_VAR}"


def test_several_placeholders_in_one_document(monkeypatch):
    monkeypatch.setenv("A", "1")
    monkeypatch.delenv("B", raising=False)

    assert _expand("a: ${A}\nb: ${B:-2}\nc: plain") == "a: 1\nb: 2\nc: plain"


@pytest.mark.parametrize("text", ["no placeholders", "$notavar", "${}", "{VAR}"])
def test_text_without_valid_placeholders_is_unchanged(text):
    assert _expand(text) == text
