"""Renaming, merging and dropping a dataset's classes while preparing it."""

from __future__ import annotations

from dataclasses import dataclass

from src.training.errors import TrainingError


@dataclass(frozen=True)
class ClassMap:
    """Source class ids to target class ids.

    Target classes are numbered in the order they first appear when walking
    the source classes in id order, so the result does not depend on the order
    of keys in the YAML file.
    """

    source_names: tuple[str, ...]
    target_names: tuple[str, ...]
    id_map: tuple[int | None, ...]

    @classmethod
    def build(
        cls,
        source_names: tuple[str, ...] | list[str],
        mapping: dict[str, str | None] | None = None,
        keep_unlisted: bool = True,
    ) -> ClassMap:
        """
        Parameters
        ----------
        source_names : sequence of str
            Class names of the source dataset, in id order.
        mapping : dict, optional
            Source name -> target name; several sources may share a target
            (merge), and ``None`` drops the class.
        keep_unlisted : bool, optional
            Keep classes the mapping does not mention under their own name.
            When ``False`` they are dropped.
        """
        source_names = tuple(source_names)
        mapping = dict(mapping or {})
        if len(set(source_names)) != len(source_names):
            raise TrainingError(f"Duplicate class names in the source: {list(source_names)}")

        unknown = sorted(set(mapping) - set(source_names))
        if unknown:
            raise TrainingError(
                f"The class mapping names {unknown}, which the source does not have. "
                f"Source classes: {list(source_names)}"
            )

        targets: list[str] = []
        id_map: list[int | None] = []
        for name in source_names:
            if name in mapping:
                target = mapping[name]
            else:
                target = name if keep_unlisted else None
            if target is None:
                id_map.append(None)
                continue
            if target not in targets:
                targets.append(target)
            id_map.append(targets.index(target))

        if not targets:
            raise TrainingError("The class mapping drops every class.")
        return cls(source_names, tuple(targets), tuple(id_map))

    def map(self, source_id: int) -> int | None:
        """Target id of a source id; ``None`` when dropped or out of range."""
        if 0 <= source_id < len(self.id_map):
            return self.id_map[source_id]
        return None

    @property
    def is_identity(self) -> bool:
        return self.target_names == self.source_names

    def describe(self) -> dict[str, str | None]:
        """Source name -> target name (``None`` when dropped), for the dataset record."""
        return {
            name: (None if target is None else self.target_names[target])
            for name, target in zip(self.source_names, self.id_map)
        }
