import numpy as np
import pytest

from benchmarks.reference_alternates import inspect_alternates


def _site(seq, atom, element="C", alt=".", occ=1, xyz=(20, 0, 0)):
    return {
        "label_asym_id": "A",
        "label_seq_id": str(seq),
        "label_atom_id": atom,
        "type_symbol": element,
        "label_alt_id": alt,
        "occupancy": str(occ),
        "Cartn_x": str(xyz[0]),
        "Cartn_y": str(xyz[1]),
        "Cartn_z": str(xyz[2]),
    }


def _cif(sites):
    fields = (
        "label_asym_id",
        "label_seq_id",
        "label_atom_id",
        "type_symbol",
        "label_alt_id",
        "occupancy",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    )
    return {f"_atom_site.{field}": [row[field] for row in sites] for field in fields}


def _inspect(sites):
    return inspect_alternates(_cif(sites), "A", np.array([[0.0, 0.0, 0.0]]))


def test_distant_sidechain_alternates_are_reviewable_and_hydrogens_ignored():
    result = _inspect(
        [
            _site(1, "CB", alt="A", occ=0.5, xyz=(7, 0, 0)),
            _site(1, "CB", alt="B", occ=0.5, xyz=(7, 1, 0)),
            _site(1, "HB", "H", "A", 0.5, (1, 0, 0)),
            _site(1, "HB", "H", "B", 0.5, (1, 1, 0)),
        ]
    )

    assert result == {
        "alternate_sites": 1,
        "alternate_positions": 2,
        "pocket_sites": 0,
        "backbone_sites": 0,
        "incomplete_sites": 0,
        "partial_without_alt": 0,
        "inconsistent_residues": 0,
        "route": "distant_sidechain_review",
    }


def test_pocket_cutoff_includes_other_atom_in_same_residue_and_six_angstrom_boundary():
    result = _inspect(
        [
            _site(1, "CB", alt="A", occ=0.5, xyz=(7, 0, 0)),
            _site(1, "CB", alt="B", occ=0.5, xyz=(7, 1, 0)),
            _site(1, "CG", xyz=(6, 0, 0)),
        ]
    )

    assert result["pocket_sites"] == 1
    assert result["route"] == "retain_sensitivity"


def test_backbone_alternates_are_retained_for_sensitivity():
    result = _inspect([_site(1, "N", alt="A", occ=0.5), _site(1, "N", alt="B", occ=0.5)])

    assert result["backbone_sites"] == 1
    assert result["route"] == "retain_sensitivity"


@pytest.mark.parametrize(
    "sites",
    [
        [_site(1, "CB", alt="A", occ=1)],
        [_site(1, "CB", alt="A", occ=0.4), _site(1, "CB", alt="B", occ=0.4)],
        [_site(1, "CB", alt="A", occ=0.5), _site(1, "CB", alt=".", occ=0.5)],
    ],
)
def test_incomplete_alt_groups_are_retained(sites):
    result = _inspect(sites)

    assert result["incomplete_sites"] == 1
    assert result["route"] == "retain_sensitivity"


def test_partial_heavy_site_without_alternates_is_retained():
    result = _inspect(
        [
            _site(1, "CB", occ=0.5, xyz=(30, 0, 0)),
            _site(2, "CG", alt="A", occ=0.5),
            _site(2, "CG", alt="B", occ=0.5),
        ]
    )

    assert result["partial_without_alt"] == 1
    assert result["route"] == "retain_sensitivity"


@pytest.mark.parametrize(
    "sites",
    [
        [_site(1, "CB", alt="A"), _site(1, "CB", alt="A")],
        [_site(1, "CB", xyz=(float("nan"), 0, 0))],
    ],
)
def test_rejects_duplicate_site_and_nonfinite_coordinates(sites):
    with pytest.raises(ValueError):
        _inspect(sites)


def test_require_alternates_in_the_replay():
    with pytest.raises(ValueError, match="missing protein alternates"):
        _inspect([_site(1, "CB", occ=0.5)])


def test_disagreeing_alternate_populations_block_the_residue_even_when_each_sum_is_one():
    result = _inspect(
        [
            _site(1, "CB", alt="A", occ=0.5),
            _site(1, "CB", alt="B", occ=0.5),
            _site(1, "CG", alt="A", occ=0.6),
            _site(1, "CG", alt="B", occ=0.4),
        ]
    )
    assert result["incomplete_sites"] == 0
    assert result["inconsistent_residues"] == 1
    assert result["route"] == "retain_sensitivity"


def test_snapshot_includes_the_full_alternate_only_queue():
    import csv
    from pathlib import Path

    root = Path(__file__).parents[1] / "Process"

    def read(name):
        with (root / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    ledger = {r["system_id"]: r for r in read("plinder-review.csv") + read("plinder-pinned-revisions.csv")}
    expected = [
        k
        for k, r in ledger.items()
        if r["source_tier"] == "sensitivity_review" and r["sensitivity_reasons"] == "alternate_location"
    ]
    rows = read("pocket-reference-alternates.csv")
    assert [r["system_id"] for r in rows] == expected
    assert len(rows) == 34
    assert sum(r["route"] == "distant_sidechain_review" for r in rows) == 27
    assert all(r["pocket_sites"] == r["backbone_sites"] == "0" for r in rows)
