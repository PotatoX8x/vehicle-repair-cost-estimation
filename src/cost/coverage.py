"""Whether ``settings.yaml`` and the cost catalogue agree on part kinds and
damage types.

The models' classes are mapped to codes in the settings, and the catalogue
prices by those codes. A code on one side only would leave parts unpriced
without an error, so the seed command, which runs before the services start,
refuses such a pair. Kinds the code cannot place are refused when the settings
load (:mod:`src.settings`).
"""

from collections.abc import Iterable

from src.settings import VisionSettings


def catalogue_problems(
    vision: VisionSettings, catalogue_kinds: Iterable[str], ruled_damage: Iterable[str]
) -> list[str]:
    """Codes of the settings the catalogue has no rows for.

    Parameters
    ----------
    catalogue_kinds : iterable of str
        Codes of ``part_kinds``.
    ruled_damage : iterable of str
        Damage types that have at least one damage rule.
    """
    problems = [
        f"part kind {kind!r} has no row in part_kinds"
        for kind in sorted(vision.part_kinds() - set(catalogue_kinds))
    ]
    problems += [
        f"damage type {damage!r} has no damage rule"
        for damage in sorted(vision.damage_types() - set(ruled_damage))
    ]
    return problems
