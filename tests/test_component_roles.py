import pytest

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("rdkit")
from benchmarks.component_roles import _growth_mentions, companion_evidence  # noqa: E402


def _cif(labels, components, types=(), first=(), second=()):
    return {
        "_atom_site.label_asym_id": labels,
        "_atom_site.label_comp_id": components,
        "_struct_conn.conn_type_id": list(types),
        "_struct_conn.ptnr1_label_asym_id": list(first),
        "_struct_conn.ptnr2_label_asym_id": list(second),
    }


def test_reports_all_companions_and_unique_connection_types_in_both_directions():
    cif = _cif(
        ["P", "L", "X", "X", "Y", "W", "Z"],
        ["ALA", "LIG", "HEM", "HEM", "SO4", "HOH", "ION"],
        ["covale", "metalc", "covale", "hydrog", "covale"],
        ["P", "X", "L", "X", "W"],
        ["X", "L", "X", "P", "Y"],
    )

    assert companion_evidence(cif, {"P", "L", "X", "Y", "W"}, "P", "L") == {
        "X": ("HEM", ("covale", "hydrog", "metalc")),
        "Y": ("SO4", ("covale",)),
    }


def test_ignores_out_of_assembly_companions():
    cif = _cif(["P", "L", "X", "Z"], ["ALA", "LIG", "HEM", "ION"])

    assert companion_evidence(cif, {"P", "L", "X"}, "P", "L") == {"X": ("HEM", ())}


def test_rejects_ambiguous_component_codes_for_a_companion():
    cif = _cif(["P", "L", "X", "X"], ["ALA", "LIG", "HEM", "ZN"])

    with pytest.raises(ValueError, match="component"):
        companion_evidence(cif, {"P", "L", "X"}, "P", "L")


def test_rejects_inconsistent_column_lengths():
    cif = _cif(["P", "L", "X"], ["ALA", "LIG", "HEM"])
    cif["_atom_site.label_comp_id"] = ["ALA", "LIG"]

    with pytest.raises(ValueError, match="shorter"):
        companion_evidence(cif, {"P", "L", "X"}, "P", "L")


def test_growth_name_is_a_literal_mention_for_the_matching_code_only():
    cif = {
        "_pdbx_entity_nonpoly.comp_id": ["GOL", "EDO"],
        "_pdbx_entity_nonpoly.name": ["GLYCEROL", "1,2-ETHANEDIOL"],
        "_exptl_crystal_grow.pdbx_details": ["20% glycerol, pH 7"],
    }
    assert _growth_mentions(cif, "GOL")
    assert not _growth_mentions(cif, "EDO")
    cif["_exptl_crystal_grow.pdbx_details"] = ["polyglycerol"]
    assert not _growth_mentions(cif, "GOL")


@pytest.mark.parametrize(
    "cofactor,flags,expected",
    [
        (False, [], "standard_review"),
        (True, [], "component_scope_review"),
        (False, [{"metalc", "growth_name"}], "component_scope_review"),
        (False, [{"other_target", "growth_name"}], "other_ligand_review"),
        (False, [{"growth_name"}, set()], "unknown_role"),
        (False, [{"growth_name"}, {"growth_name"}], "additive_review"),
    ],
)
def test_review_route_requires_evidence_for_every_omission(cofactor, flags, expected):
    from benchmarks.component_roles import role_route

    assert role_route(cofactor, flags) == expected


def test_snapshot_preserves_every_primary_review_including_revision_replacements():
    import csv

    from benchmarks.component_roles import AUDIT_DIR, _primary

    with (AUDIT_DIR / "pocket-component-roles.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["source"], r["record_id"]) for r in rows] == [(source, key) for source, key, *_ in _primary()]
    assert len(rows) == len({r["record_id"] for r in rows}) == 223
    assert sum(bool(r["companions"]) for r in rows) == 100
    assert sum(r["target_cofactor"] == "True" for r in rows) == 14
    for row in rows:
        standard = row["target_cofactor"] == "False" and not row["companions"]
        assert (row["review_route"] == "standard_review") == standard
