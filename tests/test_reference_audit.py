import numpy as np
import pytest

from benchmarks.reference_audit import inspect_receptor


def _atom(serial, name, residue, number, xyz, *, occupancy=1.0, record="ATOM", altloc=" ", chain="A", element=None):
    x, y, z = xyz
    element = element or next((char for char in name if char.isalpha()), "C")
    return (
        f"{record:<6}{serial:5d} {name:>4}{altloc}{residue:>3} {chain}{number:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{20.0:6.2f}          {element:>2}\n"
    )


def _residue(number, origin=(0.0, 0.0, 0.0), *, partial=(), record="ATOM", residue="ALA", altloc=" "):
    names = ("N", "CA", "C", "O", "CB")
    offsets = ((0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0))
    rows = []
    for index, (name, offset) in enumerate(zip(names, offsets, strict=True), start=1):
        xyz = tuple(a + b for a, b in zip(origin, offset, strict=True))
        rows.append(
            _atom(
                (number - 1) * 10 + index,
                name,
                residue,
                number,
                xyz,
                occupancy=0.5 if name in partial else 1.0,
                record=record,
                altloc=altloc if name == "CA" else " ",
                element=name[0],
            )
        )
    return "".join(rows)


def _audit(pdb, ligand=((0.0, 0.0, 0.0),)):
    return inspect_receptor(pdb.encode(), np.asarray(ligand, dtype=float))


def test_partial_occupancy_boundary_is_inclusive_at_six_angstroms():
    at_boundary = _residue(1, origin=(6.0, 0.0, 0.0), partial=("CB",))
    outside = _residue(1, origin=(6.001, 0.0, 0.0), partial=("CB",))

    assert _audit(at_boundary)["pocket_partial"] is True
    assert _audit(outside)["pocket_partial"] is False


def test_partial_backbone_and_pocket_flags_can_overlap():
    result = _audit(_residue(1, partial=("N", "CB")))

    assert result["pocket_partial"] is True
    assert result["backbone_partial"] is True
    assert result["distant_sidechain_partial"] is False


def test_distant_sidechain_partial_is_reported_separately():
    result = _audit(_residue(1, origin=(8.0, 0.0, 0.0), partial=("CB",)))

    assert result["pocket_partial"] is False
    assert result["backbone_partial"] is False
    assert result["distant_sidechain_partial"] is True


def test_water_is_ignored_and_nonwater_hetero_is_flagged():
    water = _atom(20, "O", "HOH", 2, (0, 0, 0), occupancy=0.5, record="HETATM", element="O")
    ligand = _atom(21, "C1", "LIG", 3, (0, 0, 0), record="HETATM", element="C")
    result = _audit(_residue(1) + water + ligand)

    assert result["pocket_partial"] is False
    assert result["extra_hetero"] is True


def test_numbering_gap_and_alternate_location_are_flagged():
    gap = _audit(_residue(1) + _residue(3, origin=(10, 0, 0)))
    alternate = _audit(_residue(1, altloc="A"))

    assert gap["numbering_gap"] is True
    assert alternate["alternate_location"] is True


def test_missing_backbone_atom_is_flagged():
    pdb = "".join(
        _atom(index, name, "ALA", 1, (float(index), 0, 0), element=name[0])
        for index, name in enumerate(("N", "CA", "C"), start=1)
    )
    result = _audit(pdb)

    assert result["incomplete_backbone"] is True


def test_nonstandard_residue_is_flagged():
    assert _audit(_residue(1, residue="MSE"))["nonstandard_residue"] is True


@pytest.mark.parametrize("ligand", [np.empty((0, 3)), np.array([[np.nan, 0.0, 0.0]])])
def test_empty_or_nonfinite_ligand_coordinates_are_rejected(ligand):
    with pytest.raises(ValueError):
        inspect_receptor(_residue(1).encode(), ligand)


def test_hydrogen_only_remnant_does_not_create_a_pocket_contact():
    remnant = _atom(20, "H48", "LIG", 2, (0, 0, 0), record="HETATM", element="H")
    result = _audit(_residue(1) + remnant)
    assert result["extra_hetero"] and result["hydrogen_only_hetero"]
    assert not result["pocket_hetero"]


def test_hetero_locations_are_reported_without_affecting_protein_occupancy():
    near = _atom(20, "C1", "LIG", 2, (6, 0, 0), occupancy=0.5, record="HETATM")
    far = _atom(20, "C1", "LIG", 2, (7, 0, 0), occupancy=0.5, record="HETATM")
    assert _audit(_residue(1) + near)["pocket_hetero"]
    result = _audit(_residue(1) + far)
    assert result["extra_hetero"] and not result["pocket_hetero"]
    assert not result["pocket_partial"]


def test_queue_and_source_are_verified_before_audit(tmp_path):
    from benchmarks.reference_audit import audit_archive

    source = tmp_path / "source.zip"
    source.write_bytes(b"incorrect archive")
    for queue in ([], ["test", "test"]):
        with pytest.raises(ValueError, match="distinct"):
            audit_archive(source, queue)
    with pytest.raises(ValueError, match="digest"):
        audit_archive(source, ["test"])


def test_committed_review_queue_preserves_the_strict_screen():
    import csv
    from collections import Counter
    from pathlib import Path

    path = Path(__file__).parents[1] / "Process" / "pocket-reference-audit.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({row["source_id"] for row in rows}) == 63
    counts = Counter(row["first_rejection"] for row in rows)
    assert counts[""] == 1
    partial = [row for row in rows if row["first_rejection"] == "Incomplete atom occupancy"]
    assert len(partial) == 54
    distant_only = [row for row in partial if row["pocket_partial"] == row["backbone_partial"] == "False"]
    assert len(distant_only) == 5
    assert all(
        row["distant_sidechain_partial"] == "True" and "True" in (row["zero_occupancy"], row["extra_hetero"])
        for row in distant_only
    )


def test_component_review_preserves_every_processed_primary_control():
    import csv
    from pathlib import Path

    root = Path(__file__).parents[1] / "Process"

    def read_rows(filename):
        with (root / filename).open(newline="") as stream:
            return list(csv.DictReader(stream))

    historical = {r["source_id"]: r["first_rejection"] for r in read_rows("pocket-reference-audit.csv")}
    expected = [
        (r["source_id"], historical[r["source_id"]])
        for r in read_rows("pocket-review-tiers.csv")
        if r["tier"] == "primary_review"
    ]
    expected.extend(
        (r["source_id"], r["first_rejection"]) for r in read_rows("astex-review.csv") if r["tier"] == "primary_review"
    )
    rows = read_rows("pocket-component-review.csv")
    assert [(r["source_id"], r["strict_error"]) for r in rows] == expected
    changed = [r for r in rows if r["strict_error"] != r["probe_error"]]
    assert len(changed) == 4
    assert all(r["strict_error"] == "Reference must contain protein only" and not r["probe_error"] for r in changed)
    assert [r for r in rows if r["components_set_aside"]] == changed
