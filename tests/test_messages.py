"""The UI's wording (web/assets/js/messages.js) covers every code the backend sends."""

import hashlib
import re
from pathlib import Path
from typing import get_args

from src.domain.messages import Code
from src.domain.parts import PART_KINDS
from src.domain.repair import Action
from src.domain.results import Verdict

CATALOGUE = (
    Path(__file__).resolve().parents[1] / "web" / "assets" / "js" / "messages.js"
).read_text(encoding="utf-8")


def keys(table: str) -> set[str]:
    """The keys of one object literal in messages.js."""
    body = re.search(rf"const {table} = {{\n(.*?)\n}};", CATALOGUE, re.S)
    assert body, f"{table} is not in messages.js"
    return set(re.findall(r"^  (\w+):", body.group(1), re.M))


def test_every_message_code_has_its_wording():
    assert keys("MESSAGES") == {code.value for code in Code}


def test_every_part_kind_has_its_name():
    assert keys("KINDS") == set(PART_KINDS)


def test_every_action_and_verdict_has_its_label():
    assert keys("ACTIONS") == {action.value for action in Action} | {"allowance", "none"}
    assert keys("VERDICTS") == set(get_args(Verdict))


def test_the_prompt_version_follows_the_prompt_text():
    from src.advice.advisor import PROMPT_VERSION, SYSTEM

    assert SYSTEM.startswith("You advise someone")
    assert PROMPT_VERSION == "advice-" + hashlib.sha256(SYSTEM.encode()).hexdigest()[:12]
