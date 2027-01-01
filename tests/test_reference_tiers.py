import csv
from collections import Counter

import pytest

from benchmarks.reference_tiers import AUDIT_DIR, build_review, review


def _read(name):
    with (AUDIT_DIR / name).open(newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def pair():
    screen = next(row for row in _read("pocket-reference-audit.csv") if not row["first_rejection"])
    deposit = next(
        row for row in _read("pocket-deposits.csv") if row["source_id"] == screen["source_id"] and row["major"] == "1"
    )
    return screen, deposit


def test_format_problems_remain_visible_without_inventing_internal_gaps(pair):
    screen, deposit = pair
    screen.update(first_rejection="gap", numbering_gap="True", extra_hetero="True")
    deposit.update(terminal_missing="2")
    row = review(screen, deposit)
    assert row["tier"] == "primary_review" and row["reader_pass"] == "False"
    assert set(row["review_notes"].split("|")) == {"numbering_gap", "terminal_missing", "extra_hetero"}


@pytest.mark.parametrize(
    "field", ["pocket_partial", "backbone_partial", "pocket_hetero", "zero_occupancy", "alternate_location"]
)
def test_uncertainty_remains_separate_from_primary(pair, field):
    screen, deposit = pair
    screen[field] = "True"
    assert review(screen, deposit)["tier"] == "sensitivity_review"


def test_blocking_reason_preserves_sensitivity_evidence(pair):
    screen, deposit = pair
    deposit.update(ligand_partial="", internal_missing="1", position_not_unique="1")
    row = review(screen, deposit)
    assert row["tier"] == "unresolved"
    assert row["sensitivity_reasons"] == "internal_missing"
    assert set(row["blocking_reasons"].split("|")) == {"unknown_ligand_partial", "ambiguous_position"}
    deposit.update(ligand_partial="False", occupancy_disambiguated="1")
    assert review(screen, deposit)["tier"] == "sensitivity_review"


@pytest.mark.parametrize(
    "fields", [{"unverified": "1"}, {"ligand_matched": "0"}, {"hetero_unmatched": "1"}, {"zero_only": "1"}]
)
def test_unresolved_correspondence_precedes_alternate_ligand(pair, fields):
    screen, deposit = pair
    deposit.update(fields, ligand_alt="True")
    row = review(screen, deposit)
    assert row["tier"] == "unresolved" and "ligand_alt" in row["sensitivity_reasons"]


@pytest.mark.parametrize(
    "fields", [{"occupancy_disambiguated": "1"}, {"ligand_alt": "unknown"}, {"internal_missing": "-1"}]
)
def test_invalid_input_is_rejected(pair, fields):
    screen, deposit = pair
    deposit.update(fields)
    with pytest.raises(ValueError):
        review(screen, deposit)


def test_revision_and_duplicate_guards(pair):
    screen, deposit = pair
    later = {**deposit, "major": "2", "ligand_partial": "True"}
    assert build_review([screen], [later, deposit]) == [review(screen, deposit)]
    for screens, deposits in [
        ([screen], [later]),
        ([screen, screen], [deposit]),
        ([screen], [deposit, deposit]),
        ([screen], [dict(deposit, source_id="unknown")]),
    ]:
        with pytest.raises(ValueError):
            build_review(screens, deposits)


def test_historical_table_reproduces_exactly():
    rows = build_review(_read("pocket-reference-audit.csv"), _read("pocket-deposits.csv"))
    assert rows == _read("pocket-review-tiers.csv")
    assert Counter(row["tier"] for row in rows) == {"primary_review": 4, "sensitivity_review": 48, "unresolved": 11}
