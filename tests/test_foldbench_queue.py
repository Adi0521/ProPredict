import zipfile

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
from benchmarks.foldbench_queue import screen  # noqa: E402


def _write_inputs(root):
    root.mkdir(parents=True)
    pd.DataFrame(
        [
            ["1abc", [9606], "monomeric", "X-RAY DIFFRACTION", 2.0],
            ["2def", [9606], "monomeric", "X-RAY DIFFRACTION", 2.0],
            ["3ghi", [562], "monomeric", "X-RAY DIFFRACTION", 2.0],
            ["4jkl", [9606], "dimeric", "X-RAY DIFFRACTION", 2.0],
            ["5mno", [9606], "monomeric", "X-RAY DIFFRACTION", 2.0],
        ],
        columns=[
            "entry_pdb_id",
            "entry_source_taxonomy_ids",
            "entry_oligomeric_state",
            "entry_determination_method",
            "entry_resolution",
        ],
    ).to_parquet(root / "entry_metadata.parquet", index=False)
    pd.DataFrame(
        [[entry, "protein", 120] for entry in ("1abc", "2def", "3ghi", "4jkl", "5mno")],
        columns=["entry_pdb_id", "chain_receptor_type", "chain_length"],
    ).to_parquet(root / "entry_chains.selected.parquet", index=False)
    annotations = []
    for entry in ("1abc", "2def", "3ghi", "4jkl", "5mno"):
        annotations.append([entry, f"{entry}__sys", "protein", 1, 1, 0, True, True, 9.0])
    annotations[-1][-3] = False
    pd.DataFrame(
        annotations,
        columns=[
            "entry_pdb_id",
            "system_id",
            "system_receptor_type",
            "system_num_protein_chains",
            "system_num_ligand_chains",
            "system_num_covalent_ligands",
            "system_pass_validation_criteria",
            "ligand_is_proper",
            "ligand_num_heavy_atoms",
        ],
    ).to_parquet(root / "annotation_table.review.parquet", index=False)
    pd.DataFrame(
        [[entry, 1, 2] for entry in ("1abc", "2def", "3ghi", "4jkl", "5mno")],
        columns=["entry_pdb_id", "source_mmcif_major_revision", "source_mmcif_minor_revision"],
    ).to_parquet(root / "entry_sources.parquet", index=False)
    pd.DataFrame(
        [
            ["1abc__sys", "B", "LIG", ["1.A"], "1", 1],
            ["2def__sys", "B", "LIG", ["1.A"], "1", 1],
        ],
        columns=[
            "system_id",
            "ligand_asym_id",
            "ligand_ccd_code",
            "system_protein_chains_asym_id",
            "system_biounit_id",
            "ligand_instance",
        ],
    ).to_parquet(root / "annotation_identity.parquet", index=False)
    cases = [
        ["1abc-assembly1", "A-1", "B-1", "protein", "ligand", "(LIG)"],
        ["2def-assembly1", "A-1", "B-1", "protein", "ligand", "(LIG)"],
        ["3ghi-assembly1", "A-1", "B-1", "protein", "ligand", "(LIG)"],
        ["5mno-assembly1", "A-1", "B-1", "protein", "ligand", "(LIG)"],
        ["1abc-assembly1", "A-1", "B-1", "protein", "ligand", "(BAD)"],
        ["1abc-assembly1", "A-2", "B-1", "protein", "ligand", "(LIG)"],
    ]
    pd.DataFrame(
        cases,
        columns=[
            "pdb_id",
            "native_chain_id_1",
            "native_chain_id_2",
            "native_chain_type_1",
            "native_chain_type_2",
            "ligand_id",
        ],
    ).to_csv(root / "foldbench.csv", index=False)
    with zipfile.ZipFile(root.parent / "posebusters.zip", "w") as archive:
        archive.writestr("posebusters_benchmark_set_ids.txt", "2def_LIG\n")
        archive.writestr("astex_diverse_set_ids.txt", "3ghi_LIG\n")


def test_classifies_foldbench_interfaces_and_keeps_exact_evidence(tmp_path):
    root = tmp_path / "sources"
    _write_inputs(root)

    result = screen(root)

    assert len(result) == 6
    assert result.reason_code.tolist() == [
        "matched",
        "archive_overlap",
        "outside_broad_screen",
        "no_qualifying_system_at_accession",
        "ligand_code_mismatch",
        "chain_or_assembly_mismatch",
    ]
    matched = result.iloc[0]
    assert matched.system_id == "1abc__sys"
    assert matched.ligand_ccd_code == "LIG"
    assert matched.chain_length == 120
    assert matched.source_mmcif_major_revision == 1
    assert matched.source_mmcif_minor_revision == 2
    assert result.iloc[-1].system_id == "1abc__sys"
    assert result.iloc[-1].native_chain_id_1 == "A-2"


@pytest.mark.parametrize("filename", ["entry_sources.parquet", "annotation_identity.parquet"])
def test_selected_system_requires_provenance(tmp_path, filename):
    root = tmp_path / "sources"
    _write_inputs(root)
    path = root / filename
    pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="missing"):
        screen(root)


def test_rejects_duplicate_native_rows(tmp_path):
    root = tmp_path / "sources"
    _write_inputs(root)
    path = root / "foldbench.csv"
    data = pd.read_csv(path)
    pd.concat([data, data.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicated"):
        screen(root)
