import csv
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("rdkit")
from benchmarks.astex_review import audit_archive, combine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "Process"


def test_archive_collection_is_explicit(tmp_path):
    with pytest.raises(ValueError, match="collection"):
        audit_archive(tmp_path / "missing.zip", ["1ABC_DEF"], collection="unknown")


def test_tier_precedence_preserves_reader_failures_and_source_flags():
    with (ROOT / "pocket-reference-audit.csv").open() as f:
        processed = next(row for row in csv.DictReader(f) if not row["first_rejection"])
    with (ROOT / "pocket-deposits.csv").open() as f:
        deposit = next(
            row for row in csv.DictReader(f) if row["source_id"] == processed["source_id"] and row["major"] == "1"
        )
    source = dict(
        system_id="archived",
        chain_length=deposit["declared_positions"],
        ligand_atoms=deposit["ligand_atoms"],
        source_tier="sensitivity_review",
        blocking_reasons="",
        sensitivity_reasons="alternate_location",
        review_notes="extra_hetero",
    )
    processed.update(first_rejection="protein only", extra_hetero="True")
    result = combine(source, processed, deposit)
    assert result["reader_pass"] == "False"
    assert result["processed_tier"] == "primary_review"
    assert result["tier"] == "sensitivity_review"
    assert result["review_notes"].split("|").count("extra_hetero") == 1
    deposit.update(hetero_unmatched="1")
    result = combine(source, processed, deposit)
    assert result["tier"] == "unresolved"
    assert result["blocking_reasons"] == "hetero_unmatched"
    assert result["sensitivity_reasons"] == "alternate_location"
    with pytest.raises(ValueError, match="counts"):
        combine(dict(source, chain_length=0), processed, deposit)
