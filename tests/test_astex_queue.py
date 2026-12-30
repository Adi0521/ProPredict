import zipfile

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
from benchmarks.astex_queue import screen  # noqa: E402


def _inputs(root):
    root.mkdir(parents=True)
    entries = ["1abc", "2def", "3ghi"]
    pd.DataFrame(
        [[e, [9606], "monomeric", "X-RAY DIFFRACTION", 2.0] for e in entries],
        columns=[
            "entry_pdb_id",
            "entry_source_taxonomy_ids",
            "entry_oligomeric_state",
            "entry_determination_method",
            "entry_resolution",
        ],
    ).to_parquet(root / "entry_metadata.parquet", index=False)
    pd.DataFrame(
        [[e, "protein", 120] for e in entries], columns=["entry_pdb_id", "chain_receptor_type", "chain_length"]
    ).to_parquet(root / "entry_chains.selected.parquet", index=False)
    pd.DataFrame(
        [
            [e, f"{e}__{ccd}", "protein", 1, 1, 0, True, proper, 9.0]
            for e, ccd, proper in [("1abc", "0001", True), ("1abc", "LIG", True), ("2def", "BAD", False)]
        ],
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
        [[e, 1, 2] for e in entries],
        columns=["entry_pdb_id", "source_mmcif_major_revision", "source_mmcif_minor_revision"],
    ).to_parquet(root / "entry_sources.parquet", index=False)
    pd.DataFrame(
        [
            ["1abc", f"1abc__{ccd}", ccd, f"1abc__1__1.A__1.{chain}", ["1.A"]]
            for ccd, chain in [("0001", "B"), ("LIG", "C")]
        ]
        + [["2def", "2def__BAD", "BAD", "2def__1__1.A__1.B", ["1.A"]]],
        columns=["entry_pdb_id", "system_id", "ligand_ccd_code", "ligand_id", "system_protein_chains_asym_id"],
    ).to_parquet(root / "annotation_table.parquet", index=False)
    pd.DataFrame({"pdb_id": ["3ghi-assembly1"]}).to_csv(root / "foldbench.csv", index=False)
    with zipfile.ZipFile(root.parent / "posebusters.zip", "w") as archive:
        archive.writestr("posebusters_benchmark_set_ids.txt", "")
        archive.writestr("astex_diverse_set_ids.txt", "1ABC_0001\n1ABC_LIG\n2DEF_BAD\n3GHI_XYZ\n")


def test_exact_component_identity_and_reason_codes(tmp_path):
    root = tmp_path / "sources"
    _inputs(root)
    result = screen(root)
    assert result.source_id.tolist() == ["1ABC_0001", "1ABC_LIG", "2DEF_BAD", "3GHI_XYZ"]
    assert result.reason_code.tolist() == ["matched", "matched", "not_qualifying", "foldbench_overlap"]
    assert result.iloc[0].ccd == "0001"
    assert result.iloc[0].ligand_id == "1abc__1__1.A__1.B"
    assert result.iloc[0].chain == "A"
    assert result.iloc[1].ligand_id.endswith("1.C")


def test_different_ligand_and_duplicate_annotations_cannot_supply_identity(tmp_path):
    root = tmp_path / "sources"
    _inputs(root)
    path = root / "annotation_table.parquet"
    rows = pd.read_parquet(path)
    pd.concat([rows.iloc[1:], rows.iloc[[1]]]).to_parquet(path, index=False)
    result = screen(root)
    assert result.reason_code.tolist()[:2] == ["missing_identity", "ambiguous_identity"]


def test_missing_revision_cannot_drop_source(tmp_path):
    root = tmp_path / "sources"
    _inputs(root)
    path = root / "entry_sources.parquet"
    pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="missing source"):
        screen(root)
