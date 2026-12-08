"""Importing the catalogue from CSV and reading it back for a day."""

from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy import func, select

from src.cost.seed import (
    CatalogueError,
    catalogue_is_empty,
    import_csv,
    import_directory,
)
from src.cost.snapshot import load_catalogue
from src.db import catalogue as tables
from src.domain.messages import Code, message
from tests.cost.conftest import DAY, SEED

BASE = {
    "price_sources": "code,title\nshop,A shop\n",
    "part_kinds": "code,paintable\nDoor,true\n",
    "segments": "code,name,rank\nmid,Mid-range,2\n",
    "vehicle_scopes": "code,name,segment\nmid,Mid-range,mid\n",
}


def load_base(session):
    for table, text in BASE.items():
        import_csv(session, table, text)


def count(session, model):
    return session.scalar(select(func.count()).select_from(model))


def test_the_repository_seed_imports_and_reimports_unchanged(sessions):
    with sessions() as session:
        assert catalogue_is_empty(session)
        first = import_directory(session, SEED)
        session.commit()
        again = import_directory(session, SEED)

        assert first["part_prices"].added > 0
        assert all(c.added == c.updated == 0 for c in again.values())
        catalogue = load_catalogue(session, DAY)
    assert not catalogue.empty
    assert catalogue.sources["placeholder"].title.startswith("Placeholder")


def test_a_changed_price_updates_the_row_and_a_new_date_adds_one(sessions):
    header = "part_kind,scope,quality,min_usd,max_usd,source,valid_from\n"
    with sessions() as session:
        load_base(session)
        import_csv(session, "part_prices", header + "Door,mid,oem,400,500,shop,2026-01-01\n")

        updated = import_csv(
            session, "part_prices", header + "Door,mid,oem,420,500,shop,2026-01-01\n"
        )
        added = import_csv(
            session, "part_prices", header + "Door,mid,oem,450,550,shop,2026-12-01\n"
        )

        assert (updated.added, updated.updated) == (0, 1)
        assert (added.added, added.updated) == (1, 0)
        assert count(session, tables.PartPrice) == 2

        def oem_low(day):
            return [p.cost.low for p in load_catalogue(session, day).prices]

        assert oem_low(date(2026, 11, 25)) == [420]
        assert oem_low(date(2026, 12, 1)) == [450]
        assert oem_low(date(2025, 1, 1)) == []


def test_bad_rows_are_reported_with_file_and_line_and_nothing_is_written(sessions):
    text = (
        "part_kind,scope,quality,min_usd,max_usd,source,valid_from\n"
        "Door,mid,oem,400,500,shop,2026-01-01\n"
        "Door,mid,shiny,400,500,shop,2026-01-01\n"
        "Door,mid,used,500,400,shop,2026-01-01\n"
        "Hood,mid,used,100,200,nowhere,2026-01-01\n"
    )
    with sessions() as session:
        load_base(session)
        with pytest.raises(CatalogueError) as error:
            import_csv(session, "part_prices", text, "prices.csv")

        assert count(session, tables.PartPrice) == 0
    problems = error.value.problems
    assert problems[0].startswith("prices.csv:3: quality:")
    assert problems[1].startswith("prices.csv:4:") and "min_usd is above max_usd" in problems[1]
    assert problems[2:] == [
        "prices.csv:5: part_kind: unknown code 'Hood'",
        "prices.csv:5: source: unknown code 'nowhere'",
    ]


def test_a_repeated_key_is_rejected(sessions):
    text = "code,paintable\nDoor,true\nDoor,false\n"
    with sessions() as session, pytest.raises(CatalogueError, match="part_kinds.csv:3: repeats"):
        import_csv(session, "part_kinds", text)


def test_an_unknown_column_is_rejected(sessions):
    with sessions() as session, pytest.raises(CatalogueError, match="colour"):
        import_csv(session, "part_kinds", "code,paintable,colour\nDoor,true,red\n")


def test_an_empty_kind_in_a_key_matches_the_same_row_again(sessions):
    text = "damage,part_kind,min_share,max_share,action\nDent,,0,0.15,repair_light\n"
    with sessions() as session:
        load_base(session)
        import_csv(session, "damage_rules", text)

        again = import_csv(session, "damage_rules", text.replace("0.15", "0.2"))

        assert (again.added, again.updated) == (0, 1)
        (stored,) = session.scalars(select(tables.DamageRule))
    assert stored.part_kind is None
    assert stored.max_share == Decimal("0.2")


def test_makes_are_stored_in_lower_case(sessions):
    with sessions() as session:
        load_base(session)
        import_csv(session, "make_segments", "make,model,segment\nToyota,Land Cruiser,mid\n")

        assert load_catalogue(session, DAY).make_segments == {("toyota", "land cruiser"): "mid"}


def test_files_that_are_absent_are_skipped(sessions, tmp_path):
    (tmp_path / "part_kinds.csv").write_text(BASE["part_kinds"], encoding="utf-8")

    with sessions() as session:
        assert list(import_directory(session, tmp_path)) == ["part_kinds"]


def test_rows_refer_to_scopes_by_code_and_an_empty_scope_means_any_vehicle(sessions):
    header = "part_kind,scope,variant,quality,min_usd,max_usd,source,valid_from\n"
    rows = "Door,mid,,oem,400,500,shop,2026-01-01\nDoor,,,oem,300,600,shop,2026-01-01\n"
    with sessions() as session:
        load_base(session)
        import_csv(session, "part_prices", header + rows)
        again = import_csv(session, "part_prices", header + rows)

        prices = sorted(
            (p.scope.code if p.scope else "", p.cost.low)
            for p in load_catalogue(session, DAY).prices
        )
    assert (again.added, again.updated, again.unchanged) == (0, 0, 2)
    assert prices == [("", 300), ("mid", 400)]


def test_a_scope_with_years_in_the_wrong_order_is_rejected(sessions):
    text = "code,name,year_from,year_to\nx,X,2020,2018\n"
    with sessions() as session, pytest.raises(CatalogueError, match="year_from is after year_to"):
        import_csv(session, "vehicle_scopes", text)


def test_a_row_with_more_cells_than_columns_is_rejected(sessions):
    text = "code,paintable\nDoor,true,extra\n"
    with sessions() as session, pytest.raises(CatalogueError, match="part_kinds.csv:2: more cells"):
        import_csv(session, "part_kinds", text)


def test_an_unknown_column_is_rejected_even_when_empty(sessions):
    with sessions() as session, pytest.raises(CatalogueError, match="unknown column.*colour"):
        import_csv(session, "part_kinds", "code,paintable,colour\nDoor,true,\n")


def test_an_allowance_value_must_be_one_its_condition_can_take(sessions):
    text = (
        "code,condition,value,min_usd,max_usd,description,source,valid_from\n"
        "a,damage,front-end,1,2,A,shop,2026-01-01\n"
        "b,airbags_deployed,True,1,2,B,shop,2026-01-01\n"
    )
    with sessions() as session:
        load_base(session)
        with pytest.raises(CatalogueError) as error:
            import_csv(session, "hidden_allowances", text)

    assert [p.split(": ")[0] for p in error.value.problems] == [
        "hidden_allowances.csv:2",
        "hidden_allowances.csv:3",
    ]
    assert "front_end" in error.value.problems[0]


def test_two_scopes_matching_the_same_vehicles_are_rejected(sessions):
    text = "code,name,make,model\nm3,Model 3,tesla,model 3\nthree,Three,tesla,model 3\n"
    with sessions() as session, pytest.raises(CatalogueError, match="'three' can match the same"):
        import_csv(session, "vehicle_scopes", text)


def test_a_rule_reaching_the_whole_part_leaves_max_share_empty(sessions):
    text = "damage,min_share,max_share,action\nDent,0.5,1,replace\n"
    with sessions() as session, pytest.raises(CatalogueError, match="max_share"):
        import_csv(session, "damage_rules", text)


def test_rows_a_file_drops_are_reported_and_removed_only_when_pruning(sessions, tmp_path):
    rules = tmp_path / "damage_rules.csv"
    rules.write_text(
        "damage,min_share,max_share,action\nDent,0,0.15,repair_light\nDent,0.15,,repair_heavy\n",
        encoding="utf-8",
    )
    with sessions() as session:
        import_directory(session, tmp_path)
        rules.write_text(
            "damage,min_share,max_share,action\nDent,0,0.2,repair_light\nDent,0.2,,repair_heavy\n",
            encoding="utf-8",
        )

        kept = import_directory(session, tmp_path)["damage_rules"]
        pruned = import_directory(session, tmp_path, prune=True)["damage_rules"]

        shares = sorted(r.min_share for r in load_catalogue(session, DAY).rules)
    assert [r.min_share for r in kept.stale] == [Decimal("0.15")]
    assert pruned.removed == 1
    assert shares == [Decimal(0), Decimal("0.2")]


def test_with_the_shipped_seed_no_damage_a_rule_covers_is_priced_at_zero(sessions):
    from src.cost.engine import estimate
    from src.domain.lot import LotInput

    with sessions() as session:
        import_directory(session, SEED)
        catalogue = load_catalogue(session, DAY)
    kinds = sorted(catalogue.paintable)
    damage = sorted({r.damage for r in catalogue.rules})
    free = []
    for kind in kinds:
        for name in damage:
            for share in (0.05, 0.25, 0.5):
                entry = {
                    "part": kind.lower(),
                    "kind": kind,
                    "part_share": share,
                    "damage": [{"type": name, "confidence": 0.9}],
                }
                (line,) = estimate([entry], LotInput(make="Toyota"), catalogue).lines
                # Damage that does not belong on the part has no rule and is not priced
                if line.high == 0 and line.reason != message(Code.NO_RULE_APPLIES):
                    free.append((kind, name, share, line.action))
    # A scratched licence plate is left as it is
    assert {(k, d) for k, d, _, _ in free} == {("license_plate", "scratch")}


def test_a_reference_must_name_a_row_the_imported_file_lists(sessions, tmp_path):
    for table, text in BASE.items():
        (tmp_path / f"{table}.csv").write_text(text, encoding="utf-8")
    prices = tmp_path / "part_prices.csv"
    prices.write_text(
        "part_kind,scope,quality,min_usd,max_usd,source,valid_from\n"
        "Door,mid,oem,400,500,shop,2026-01-01\n",
        encoding="utf-8",
    )
    with sessions() as session:
        import_directory(session, tmp_path)
        (tmp_path / "vehicle_scopes.csv").write_text("code,name,segment\n", encoding="utf-8")

        with pytest.raises(CatalogueError) as error:
            import_directory(session, tmp_path, prune=True)

    assert error.value.problems == ["part_prices.csv:2: scope: not in vehicle_scopes.csv 'mid'"]


def test_scopes_written_differently_but_matching_the_same_cars_are_rejected(sessions):
    text = (
        "code,name,make,model\n"
        "a,A,mercedes-benz|mercedes,a class|a\n"
        "b,B,Mercedes|Mercedes Benz,A|A-Class\n"
    )
    with sessions() as session, pytest.raises(CatalogueError, match="'b' can match the same"):
        import_csv(session, "vehicle_scopes", text)


def test_every_damage_type_in_the_rules_is_one_the_damage_model_reports():
    from src.settings import load_settings

    rules = (SEED / "damage_rules.csv").read_text(encoding="utf-8").splitlines()[1:]

    assert {line.split(",")[0] for line in rules} <= load_settings().vision.damage_types()


def test_the_shipped_settings_and_seed_cover_each_other():
    from src.cost.coverage import catalogue_problems
    from src.settings import load_settings

    vision = load_settings().vision
    kinds = (SEED / "part_kinds.csv").read_text(encoding="utf-8").splitlines()[1:]
    rules = (SEED / "damage_rules.csv").read_text(encoding="utf-8").splitlines()[1:]

    assert catalogue_problems(
        vision, {line.split(",")[0] for line in kinds}, {line.split(",")[0] for line in rules}
    ) == []


def test_every_kind_in_the_seed_is_one_the_code_can_place():
    from src.domain.parts import PART_KINDS

    kinds = (SEED / "part_kinds.csv").read_text(encoding="utf-8").splitlines()[1:]

    assert {line.split(",")[0] for line in kinds} <= PART_KINDS.keys()


def test_a_scope_renamed_in_its_file_is_replaced_when_pruning(sessions, tmp_path):
    for table, text in BASE.items():
        (tmp_path / f"{table}.csv").write_text(text, encoding="utf-8")
    scopes = tmp_path / "vehicle_scopes.csv"
    scopes.write_text("code,name,segment,make\nmid,Mid,mid,\nold,Tesla,,tesla\n", encoding="utf-8")
    with sessions() as session:
        import_directory(session, tmp_path)
        session.commit()
        scopes.write_text(
            "code,name,segment,make\nmid,Mid,mid,\nnew,Tesla,,tesla\n", encoding="utf-8"
        )

        with pytest.raises(CatalogueError, match="'new' can match the same vehicles as 'old'"):
            import_directory(session, tmp_path)
        session.rollback()
        counts = import_directory(session, tmp_path, prune=True)

        codes = {s.code for s in session.scalars(select(tables.VehicleScope))}
    assert counts["vehicle_scopes"].removed == 1
    assert codes == {"mid", "new"}


def test_scopes_sharing_one_of_their_alternatives_are_rejected(sessions):
    text = "code,name,make,model\na,A,mercedes-benz,a|a class\nb,B,mercedes-benz,a\n"
    with sessions() as session, pytest.raises(CatalogueError, match="'b' can match the same"):
        import_csv(session, "vehicle_scopes", text)


def test_scopes_with_different_alternatives_are_accepted(sessions):
    text = "code,name,make,model\na,A,mercedes-benz,a|a class\nb,B,mercedes-benz,c|c class\n"
    with sessions() as session:
        assert import_csv(session, "vehicle_scopes", text).added == 2


def test_scopes_whose_years_overlap_are_rejected(sessions):
    text = "code,name,make,year_from,year_to\na,A,bmw,2012,2018\nb,B,bmw,2015,\n"
    with sessions() as session, pytest.raises(CatalogueError, match="'b' can match the same"):
        import_csv(session, "vehicle_scopes", text)


def test_scopes_whose_years_do_not_meet_are_accepted(sessions):
    text = "code,name,make,year_from,year_to\na,A,bmw,,2014\nb,B,bmw,2015,2020\n"
    with sessions() as session:
        assert import_csv(session, "vehicle_scopes", text).added == 2


def test_a_model_scope_starting_another_ones_model_is_rejected(sessions):
    text = "code,name,make,model\na,A,bmw,3\nb,B,bmw,3 series\n"
    with sessions() as session, pytest.raises(CatalogueError, match="'b' can match the same"):
        import_csv(session, "vehicle_scopes", text)


def test_a_trim_scope_holding_another_ones_trim_is_rejected(sessions):
    text = "code,name,make,trim\na,A,mercedes-benz,amg\nb,B,mercedes-benz,amg line\n"
    with sessions() as session, pytest.raises(CatalogueError, match="'b' can match the same"):
        import_csv(session, "vehicle_scopes", text)


def test_overlapping_scopes_are_accepted_when_one_is_more_specific(sessions):
    text = "code,name,make,model,year_from\na,A,bmw,3,\nb,B,bmw,3 series,2015\n"
    with sessions() as session:
        assert import_csv(session, "vehicle_scopes", text).added == 2


def test_trims_sharing_words_where_they_meet_are_rejected(sessions):
    text = "code,name,make,trim\na,A,mercedes-benz,amg line\nb,B,mercedes-benz,line night\n"
    with sessions() as session, pytest.raises(CatalogueError, match="'b' can match the same"):
        import_csv(session, "vehicle_scopes", text)


def test_trims_without_words_in_common_are_accepted(sessions):
    text = "code,name,make,trim\na,A,mercedes-benz,amg line\nb,B,mercedes-benz,night edition\n"
    with sessions() as session:
        assert import_csv(session, "vehicle_scopes", text).added == 2


def test_a_scope_that_names_no_vehicles_is_rejected(sessions):
    text = "code,name\neverything,Everything\n"
    with sessions() as session, pytest.raises(CatalogueError, match="names no segment"):
        import_csv(session, "vehicle_scopes", text)


def test_a_scope_whose_make_lists_no_names_is_rejected(sessions):
    text = "code,name,segment,make\nodd,Odd,mid,|\n"
    with sessions() as session, pytest.raises(CatalogueError, match="lists no names"):
        import_csv(session, "vehicle_scopes", text)

