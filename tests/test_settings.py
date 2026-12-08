import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.settings import DEFAULT_TUNING, ApiSettings, LoggingSettings, Settings, load_settings

REQUIRED = {
    "database": {"url": "sqlite://"},
    "storage": {"endpoint_url": "x", "bucket": "b", "access_key": "a", "secret_key": "s"},
    "queue": {"broker_url": "memory://"},
    "vision": {
        "parts": {
            "weights": "parts.pt",
            "classes": [{"model": "hood", "name": "Hood", "kind": "hood", "color": [1, 2, 3]}],
        }
    },
}


def test_the_shipped_settings_are_valid():
    settings = load_settings()

    assert settings.vision.parts.classes
    assert settings.llm.advice is None or settings.llm.advice.provider


def test_the_required_blocks_are_enough_and_the_rest_default():
    settings = Settings.model_validate(REQUIRED)

    assert settings.cost.min_confidence == 0.5
    assert settings.retention is None and settings.tracing is None
    assert settings.storage.region == "us-east-1"


def test_a_misspelt_key_is_refused_with_its_path():
    with pytest.raises(ValidationError, match="cost.min_confidense"):
        Settings.model_validate({**REQUIRED, "cost": {"min_confidense": 0.4}})


def test_a_value_of_the_wrong_type_is_refused():
    with pytest.raises(ValidationError, match="jobs.max_attempts"):
        Settings.model_validate({**REQUIRED, "jobs": {"max_attempts": "often"}})


def test_allowed_origins_are_split_on_commas():
    api = ApiSettings(allowed_origins="https://a.example, https://b.example,")

    assert api.allowed_origins == ["https://a.example", "https://b.example"]


def test_the_api_version_is_the_project_version():
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text("utf-8")

    assert ApiSettings().version == tomllib.loads(pyproject)["project"]["version"]


def test_the_log_level_is_read_in_any_case():
    assert LoggingSettings(level="WARNING").level == "warning"


def test_an_llm_task_passes_unknown_keys_to_its_provider():
    settings = Settings.model_validate(
        {**REQUIRED, "llm": {"advice": {"provider": "anthropic", "model": "m", "timeout": 5}}}
    )

    assert settings.llm.advice.options == {"model": "m", "timeout": 5}


def test_a_retry_without_attempts_is_refused():
    with pytest.raises(ValidationError, match="at least one attempt"):
        Settings.model_validate(
            {**REQUIRED, "llm": {"advice": {"provider": "anthropic", "retry": {"attempts": 0}}}}
        )


def test_a_tuning_value_overrides_its_default_and_keeps_the_rest():
    vision = {**REQUIRED["vision"], "tuning": {"damage": {"min_on_part": 0.3}}}

    tuning = Settings.model_validate({**REQUIRED, "vision": vision}).vision.tuning

    assert tuning.damage.min_on_part == 0.3
    assert tuning.damage == DEFAULT_TUNING.damage.model_copy(update={"min_on_part": 0.3})
    assert tuning.framing == DEFAULT_TUNING.framing


def test_a_tuning_share_above_one_is_refused():
    vision = {**REQUIRED["vision"], "tuning": {"framing": {"min_inside": 1.5}}}

    with pytest.raises(ValidationError, match="vision.tuning.framing.min_inside"):
        Settings.model_validate({**REQUIRED, "vision": vision})
