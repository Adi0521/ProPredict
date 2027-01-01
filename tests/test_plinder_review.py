import gzip
from types import SimpleNamespace

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("rdkit")
from benchmarks import plinder_review as audit  # noqa: E402

SDF = b"""mock
     RDKit          3D

  1  0  0  0  0  0  0  0  0  0999 V2000
    1.0000    1.0000    1.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
M  END
$$$$
"""
CIF = """data_1ABC
_entry.id 1ABC
_pdbx_audit_revision_history.major_revision 1
_pdbx_audit_revision_history.minor_revision 2
_pdbx_struct_assembly_gen.assembly_id 1
_pdbx_struct_assembly_gen.oper_expression 1
_pdbx_struct_assembly_gen.asym_id_list A,B
_pdbx_poly_seq_scheme.asym_id A
_pdbx_poly_seq_scheme.seq_id 1
loop_
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.label_comp_id
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.label_alt_id
_atom_site.occupancy
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.pdbx_PDB_model_num
A 1 GLY N N . 1 0 0 0 1 ? 1
A 1 GLY CA C . 1 0 0 1 1 ? 1
A 1 GLY C C . 1 0 0 2 1 ? 1
A 1 GLY O O . 1 0 0 3 1 ? 1
B . LIG C1 C . 1 1 1 1 2 ? 1
"""


@pytest.fixture
def row():
    return SimpleNamespace(
        entry_pdb_id="1abc",
        source_mmcif_major_revision=1,
        source_mmcif_minor_revision=2,
        chain_length=1,
        ligand_num_heavy_atoms=1,
        system_id="1abc__1__1.A__1.B",
        ligand_asym_id="B",
        system_protein_chains_asym_id=["1.A"],
        system_biounit_id="1",
        ligand_instance=1,
        ligand_ccd_code="LIG",
    )


def _write(root, data=CIF, major=1):
    source = root / "plinder-deposits"
    source.mkdir(exist_ok=True)
    (source / f"pdb_00001abc_xyz_v{major}-2.cif.gz").write_bytes(gzip.compress(data.encode()))
    (root / "plinder-sdf").mkdir(exist_ok=True)
    (root / "plinder-sdf" / "1abc_B.sdf").write_bytes(SDF)


def test_exact_match_and_overlapping_reasons(tmp_path, row):
    _write(tmp_path)
    assert audit.assess(row, tmp_path)["source_tier"] == "primary_review"
    partial = CIF.replace("N N . 1", "N N . 0.5")
    _write(tmp_path, partial)
    result = audit.assess(row, tmp_path)
    assert result["source_tier"] == "sensitivity_review"
    assert result["sensitivity_reasons"] == "pocket_partial|backbone_partial"
    _write(tmp_path, partial.replace("GLY O O", "GLY X O"))
    result = audit.assess(row, tmp_path)
    assert result["source_tier"] == "unresolved"
    assert result["blocking_reasons"] == "incomplete_backbone"
    assert result["sensitivity_reasons"] == "pocket_partial|backbone_partial"


def test_requires_exact_first_major_revision(tmp_path, row):
    assert audit.assess(row, tmp_path)["blocking_reasons"] == "missing_revision"
    _write(tmp_path, CIF.replace("minor_revision 2", "minor_revision 3"))
    assert audit.assess(row, tmp_path)["blocking_reasons"] == "revision_mismatch"
    row.source_mmcif_major_revision = 2
    _write(tmp_path, CIF.replace("major_revision 1", "major_revision 2"), major=2)
    assert audit.assess(row, tmp_path)["blocking_reasons"] == "different_major_revision"


def test_exact_revision_allows_matching_later_major_and_runs_evidence(tmp_path, row):
    row.source_mmcif_major_revision = 2
    later = CIF.replace("major_revision 1", "major_revision 2")
    _write(tmp_path, later, major=2)

    assert audit.assess(row, tmp_path)["blocking_reasons"] == "different_major_revision"
    assert audit.assess(row, tmp_path, exact_revision=True)["source_tier"] == "primary_review"

    partial = later.replace("N N . 1", "N N . 0.5")
    _write(tmp_path, partial, major=2)
    result = audit.assess(row, tmp_path, exact_revision=True)
    assert result["source_tier"] == "sensitivity_review"
    assert result["sensitivity_reasons"] == "pocket_partial|backbone_partial"

    _write(tmp_path, later.replace("minor_revision 2", "minor_revision 3"), major=2)
    assert audit.assess(row, tmp_path, exact_revision=True)["blocking_reasons"] == "revision_mismatch"

    (tmp_path / "plinder-deposits" / "pdb_00001abc_xyz_v2-2.cif.gz").unlink()
    assert audit.assess(row, tmp_path, exact_revision=True)["blocking_reasons"] == "missing_revision"


@pytest.mark.parametrize("value", [None, 0, 1, "yes"])
def test_exact_revision_requires_bool(tmp_path, row, value):
    with pytest.raises(ValueError, match="exact_revision must be a bool"):
        audit.assess(row, tmp_path, exact_revision=value)


@pytest.mark.parametrize(
    ("original", "replacement", "reason"),
    [
        ("oper_expression 1", "oper_expression (1-3)", "assembly_operations"),
        ("asym_id_list A,B", "asym_id_list A", "assembly_correspondence"),
        ("C1 C . 1", "C1 C . -1", "invalid_atom_site"),
        ("C1 C . 1 1", "C1 C . 1 2", "ligand_incomplete"),
        ("C1 C . 1", "C1 N . 1", "ligand_incomplete"),
    ],
)
def test_unresolved_evidence(tmp_path, row, original, replacement, reason):
    _write(tmp_path, CIF.replace(original, replacement))
    assert audit.assess(row, tmp_path)["blocking_reasons"] == reason


def test_tied_positions_do_not_establish_correspondence():
    position = ("C", (1.0, 1.0, 1.0))
    assert audit._ligand_matches(SDF, [position, position])[1] == 0


def test_filename_cannot_leave_snapshot(tmp_path, row):
    row.ligand_asym_id = "/../../other"
    with pytest.raises(ValueError, match="identifier"):
        audit.assess(row, tmp_path)


def test_exactly_one_identity_required(tmp_path, row, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    data = pd.DataFrame([vars(row)])
    monkeypatch.setattr(audit, "load_queue", lambda _: data[["system_id"]])
    path = sources / "annotation_identity.parquet"
    data.to_parquet(path)
    assert audit.load_records(tmp_path).system_id.tolist() == [row.system_id]
    pd.concat([data, data]).to_parquet(path)
    with pytest.raises(pd.errors.MergeError):
        audit.load_records(tmp_path)
    data.iloc[:0].to_parquet(path)
    with pytest.raises(ValueError, match="missing PLINDER"):
        audit.load_records(tmp_path)


def test_later_revision_audit_replaces_only_the_historical_revision_blocks():
    from pathlib import Path

    root = Path(__file__).parents[1] / "Process"
    old = pd.read_csv(root / "plinder-review.csv", keep_default_na=False)
    replay = pd.read_csv(root / "plinder-pinned-revisions.csv", keep_default_na=False)
    blocked = old[old.blocking_reasons == "different_major_revision"]
    keys = ["system_id", "entry_pdb_id", "chain_length", "ligand_atoms", "major", "minor"]
    pd.testing.assert_frame_equal(blocked[keys].reset_index(drop=True), replay[keys])
    assert replay.system_id.is_unique and replay.major.gt(1).all()
    assert replay.source_tier.value_counts().to_dict() == {
        "primary_review": 4,
        "sensitivity_review": 29,
        "unresolved": 15,
    }
    assert replay.blocking_reasons.ne("").equals(replay.source_tier.eq("unresolved"))


def test_shared_evaluation_preserves_holds_and_policy(tmp_path, row):
    from benchmarks.screen_evidence import evaluate, resolve_files
    from benchmarks.screen_policy import load_policy

    row.source = "astex"
    policy = load_policy()
    paths = resolve_files(tmp_path, row)
    assert evaluate(row, paths, None, policy)["blocking_reasons"] == "missing_revision"
    paths[0].parent.parent.mkdir()
    _write(tmp_path / "unified")
    annotations = pd.DataFrame(columns=["entry_pdb_id", "system_id"])
    result = evaluate(row, paths, annotations, policy)
    assert result["source_tier"] == "primary_review"
    assert result["terminal_route"] == "mapping_hold"
    assert result["component_route"] == "component_hold"
    radius = policy.model_copy(update={"pocket_radius": 0.1})
    assert evaluate(row, paths, None, radius)["blocking_reasons"] == "empty_pocket"
    paths[1].write_bytes(SDF.replace(b"1.0000", b"1.0010"))
    tight = policy.model_copy(update={"coordinate_tolerance": 0.0001})
    assert evaluate(row, paths, None, tight)["blocking_reasons"] == "ligand_incomplete"
    paths[0].write_bytes(b"bad deposit")
    assert evaluate(row, paths, None, policy)["blocking_reasons"].startswith("invalid_source:")


def test_screen_reclassification_keeps_historical_default(tmp_path, row):
    from benchmarks.screen_policy import load_policy

    _write(tmp_path, CIF.replace("N N . 1", "N N . 0.5"))
    original = load_policy()
    policy = original.model_copy(
        update={
            "blocked_flags": original.blocked_flags + original.sensitivity_flags,
            "sensitivity_flags": (),
        }
    )
    assert audit.assess(row, tmp_path)["source_tier"] == "sensitivity_review"
    result, _ = audit.assess_files(row, *audit.source_paths(row, tmp_path), exact_revision=True, policy=policy)
    assert result["source_tier"] == "unresolved"
