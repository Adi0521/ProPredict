import pytest

from benchmarks.reference_termini import terminal_evidence

POSITIONS = ((2, "X", 11, "", "GLY"), (3, "X", 12, "", "ALA"))


def _cif(*, missing=(1, 4), details=None, alignment=(2, 3)):
    seq = ((1, "SER"), (2, "GLY"), (3, "ALA"), (4, "THR"))
    details = details if details is not None else ["expression tag", "cloning artifact"][: len(missing)]
    cif = {
        "_pdbx_poly_seq_scheme.asym_id": ["A"] * 4,
        "_pdbx_poly_seq_scheme.seq_id": [str(i) for i, _ in seq],
        "_pdbx_poly_seq_scheme.mon_id": [name for _, name in seq],
        "_pdbx_poly_seq_scheme.pdb_strand_id": ["X"] * 4,
        "_pdbx_poly_seq_scheme.entity_id": ["1"] * 4,
        "_entity_poly_seq.entity_id": ["1"] * 4,
        "_entity_poly_seq.num": [str(i) for i, _ in seq],
        "_entity_poly_seq.mon_id": [name for _, name in seq],
        "_pdbx_unobs_or_zero_occ_residues.PDB_model_num": ["1"] * len(missing),
        "_pdbx_unobs_or_zero_occ_residues.polymer_flag": ["Y"] * len(missing),
        "_pdbx_unobs_or_zero_occ_residues.label_asym_id": ["A"] * len(missing),
        "_pdbx_unobs_or_zero_occ_residues.label_seq_id": [str(i) for i in missing],
        "_pdbx_unobs_or_zero_occ_residues.label_comp_id": [dict(seq)[i] for i in missing],
        "_struct_ref_seq.align_id": ["1"] if alignment else [],
        "_struct_ref_seq.pdbx_strand_id": ["X"] if alignment else [],
        "_struct_ref_seq.seq_align_beg": [str(alignment[0])] if alignment else [],
        "_struct_ref_seq.seq_align_end": [str(alignment[1])] if alignment else [],
        "_struct_ref_seq_dif.align_id": ["1"] * len(missing),
        "_struct_ref_seq_dif.pdbx_pdb_strand_id": ["X"] * len(missing),
        "_struct_ref_seq_dif.seq_num": [str(i) for i in missing],
        "_struct_ref_seq_dif.mon_id": [dict(seq)[i] for i in missing],
        "_struct_ref_seq_dif.details": list(details),
        "_struct_ref_seq_dif.db_mon_id": ["?"] * len(missing),
    }
    return cif


def test_explicit_terminal_tags_outside_alignment_are_reviewable():
    result = terminal_evidence(_cif(), POSITIONS)

    assert {key: result[key] for key in ("n_missing", "c_missing", "tagged", "aligned", "unclassified", "route")} == {
        "n_missing": 1,
        "c_missing": 1,
        "tagged": 2,
        "aligned": 0,
        "unclassified": 0,
        "route": "tag_only_review",
    }


def test_aligned_missing_terminus_is_held():
    result = terminal_evidence(_cif(alignment=(1, 3)), POSITIONS)

    assert result["aligned"] == 1
    assert result["route"] == "aligned_terminus_hold"


@pytest.mark.parametrize(
    "cif",
    [
        _cif(details=("expression tag", "unknown")),
        _cif(missing=()),
        _cif(alignment=None),
    ],
)
def test_unclassified_or_unannotated_missing_positions_are_held(cif):
    result = terminal_evidence(cif, POSITIONS)

    assert result["route"] == "unclassified_hold"


def test_aligned_terminal_position_has_precedence():
    result = terminal_evidence(_cif(alignment=(1, 4)), POSITIONS)

    assert result["route"] == "aligned_terminus_hold"


@pytest.mark.parametrize(
    "field,value",
    [
        ("_pdbx_unobs_or_zero_occ_residues.label_comp_id", "GLY"),
        ("_entity_poly_seq.mon_id", "VAL"),
    ],
)
def test_rejects_unobserved_identity_or_entity_sequence_mismatch(field, value):
    cif = _cif()
    cif[field][0] = value

    with pytest.raises(ValueError):
        terminal_evidence(cif, POSITIONS)


def test_a_tag_with_a_database_residue_or_without_absence_evidence_stays_on_hold():
    cif = _cif()
    cif["_struct_ref_seq_dif.db_mon_id"][0] = "SER"
    assert terminal_evidence(cif, POSITIONS)["route"] == "unclassified_hold"
    cif = {k: v for k, v in _cif().items() if not k.startswith("_pdbx_unobs_or_zero_occ_residues.")}
    assert terminal_evidence(cif, POSITIONS)["route"] == "unclassified_hold"


def test_snapshot_reconciles_missing_residues_and_routes():
    import csv
    from collections import Counter
    from pathlib import Path

    root = Path(__file__).parents[1] / "Process"

    def read(name):
        with (root / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    rows = read("pocket-reference-termini.csv")
    assert len(rows) == len({r["record_id"] for r in rows}) == 185
    plinder = [r for r in rows if r["source"] == "plinder"]
    ledger = {r["system_id"]: r for r in read("plinder-review.csv") + read("plinder-pinned-revisions.csv")}
    assert {r["record_id"] for r in plinder} == {
        k
        for k, r in ledger.items()
        if r["source_tier"] == "primary_review" and "terminal_missing" in r["review_notes"].split("|")
    }
    for row in rows:
        missing = int(row["n_missing"]) + int(row["c_missing"])
        assert missing == int(row["unobserved_confirmed"])
        assert missing == sum(int(row[k]) for k in ("tagged", "aligned", "unclassified"))
        assert (row["route"] == "tag_only_review") == (int(row["tagged"]) == missing)
    assert Counter(r["route"] for r in plinder) == {
        "tag_only_review": 15,
        "unclassified_hold": 7,
        "aligned_terminus_hold": 157,
    }
    clean = [
        r["record_id"]
        for r in plinder
        if r["route"] == "tag_only_review"
        and r["component_route"] == "standard_review"
        and r["review_notes"] == "terminal_missing"
    ]
    labels = {r["row_id"]: r["joint_50"] for r in read("pocket-overlap-labels.csv")}
    assert len(clean) == 11 and len({labels[key] for key in clean}) == 1
