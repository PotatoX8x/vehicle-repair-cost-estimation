from enum import StrEnum


class Action(StrEnum):
    """Work on a damaged part, from the least to the most severe."""

    REFINISH = "refinish"
    REPAIR_LIGHT = "repair_light"
    REPAIR_HEAVY = "repair_heavy"
    REPLACE = "replace"


ACTIONS: tuple[str, ...] = tuple(action.value for action in Action)

# Higher is more severe; lines that are not an action on a part rank 0
SEVERITY: dict[str, int] = {action: rank for rank, action in enumerate(ACTIONS, start=1)}

# What a cost line holds: an action, an allowance for unseen damage, or no work
LINE_ACTIONS: tuple[str, ...] = (*ACTIONS, "allowance", "none")
