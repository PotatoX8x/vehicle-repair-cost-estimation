"""Load the cost catalogue from CSV.

    python -m src.cost seed                 costs/seed/*.csv into the database
    python -m src.cost seed --prune         and delete rows the files do not list
    python -m src.cost seed --if-empty      only into an empty catalogue
    python -m src.cost seed --dir other/

Then checks that the catalogue covers the part kinds and damage types of
``settings.yaml`` (:mod:`src.cost.coverage`), and exits with an error if not.
"""

import argparse
import sys
from pathlib import Path

from sqlalchemy import select

from src.core.paths import detect_project_root
from src.cost.coverage import catalogue_problems
from src.cost.seed import CatalogueError, catalogue_is_empty, import_directory
from src.db import catalogue as tables
from src.db.session import make_engine, make_session_factory
from src.settings import VisionSettings, load_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.cost", description=__doc__.split("\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    seed = commands.add_parser("seed", help="import the catalogue CSV files")
    seed.add_argument("--dir", type=Path, default=detect_project_root() / "costs" / "seed")
    seed.add_argument(
        "--prune", action="store_true", help="delete rows the files do not list"
    )
    seed.add_argument(
        "--if-empty", action="store_true", help="do nothing when the catalogue has rows"
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    engine = make_engine(settings.database.url)
    with make_session_factory(engine)() as session:
        if args.if_empty and not catalogue_is_empty(session):
            print("The cost catalogue already has rows; nothing imported")
            return _check_coverage(session, settings.vision)
        try:
            counts = import_directory(session, args.dir, prune=args.prune)
        except CatalogueError as exc:
            print(f"Nothing imported, {len(exc.problems)} problem(s):", file=sys.stderr)
            for problem in exc.problems:
                print(f"  {problem}", file=sys.stderr)
            return 1
        session.commit()
    stale = 0
    for table, count in counts.items():
        line = f"{table}: {count.added} added, {count.updated} updated, {count.unchanged} unchanged"
        if count.removed:
            line += f", {count.removed} removed"
        elif count.stale:
            line += f", {len(count.stale)} not in the file"
            stale += len(count.stale)
        print(line)
    if stale:
        print(f"{stale} row(s) are not in the files; run with --prune to delete them")
    with make_session_factory(engine)() as session:
        return _check_coverage(session, settings.vision)


def _check_coverage(session, vision: VisionSettings) -> int:
    problems = catalogue_problems(
        vision,
        session.scalars(select(tables.PartKind.code)),
        session.scalars(select(tables.DamageRule.damage).distinct()),
    )
    if not problems:
        return 0
    print(
        f"settings.yaml and the cost catalogue disagree, {len(problems)} problem(s):",
        file=sys.stderr,
    )
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
