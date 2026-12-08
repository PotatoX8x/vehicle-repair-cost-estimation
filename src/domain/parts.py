"""Kinds of car part: what each one's code means for placing and naming it.

Codes are the identifiers ``settings.yaml`` and the cost catalogue
(``costs/seed/part_kinds.csv``) refer to; display labels live with the model
classes in ``settings.yaml``. Damage types have codes too, but no geometry:
they are listed by the damage model's classes and priced by the damage rules.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PartKind:
    """How parts of one kind are told apart and named.

    Attributes
    ----------
    placed_by : tuple[str, ...]
        Which of ``side`` and ``end`` tell parts of this kind apart; empty for
        a part the car has one of (the hood).
    face : str or None
        The face of the car it sits on: ``flank`` (left or right side) or
        ``end`` (front or rear face).
    end : str or None
        The end it is always at, a reference for which way the car faces.
    units : bool
        Made of separate units (the halves of a rear light), each measured on
        its own.
    name : str or None
        Template of a placed part's name, filled from ``placed_by``.
    """

    placed_by: tuple[str, ...] = ()
    face: str | None = None
    end: str | None = None
    units: bool = False
    name: str | None = None


PART_KINDS: dict[str, PartKind] = {
    "wheel": PartKind(("side", "end"), "flank", name="{end} {side} wheel"),
    "door": PartKind(("side", "end"), "flank", name="{end} {side} door"),
    "mirror": PartKind(("side",), "flank", name="{side} mirror"),
    "headlight": PartKind(
        ("side",), "end", end="front", units=True, name="front {side} headlight"
    ),
    "rear_light": PartKind(("side",), "end", end="rear", units=True, name="rear {side} light"),
    "bumper": PartKind(("end",), "end", name="{end} bumper"),
    "fender": PartKind(("side",), "flank", end="front", name="front {side} fender"),
    "quarter_panel": PartKind(
        ("side",), "flank", end="rear", name="rear {side} quarter panel"
    ),
    "rocker_panel": PartKind(("side",), "flank", name="{side} rocker panel"),
    "window": PartKind(("side", "end"), "flank", units=True, name="{end} {side} window"),
    "license_plate": PartKind(("end",), "end", name="{end} license plate"),
    "hood": PartKind(end="front"),
    "windscreen": PartKind(end="front"),
    "grille": PartKind(end="front"),
    "rear_glass": PartKind(end="rear"),
    "trunk": PartKind(end="rear"),
    "roof": PartKind(),
}

# For a kind the table does not list: a part named by its label alone
UNPLACED = PartKind()


def part_kind(code: str | None) -> PartKind:
    return PART_KINDS.get(code or "", UNPLACED)


def spoken(code: str) -> str:
    """A code as words in running text: ``rear_light`` as "rear light"."""
    return code.replace("_", " ")
