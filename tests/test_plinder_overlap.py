import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
from benchmarks import plinder_overlap as overlap  # noqa: E402


@pytest.fixture
def inputs(tmp_path):
    system = "1abc__1__1.A__1.B"
    pd.DataFrame(
        [[system, "1abc", "primary_review", 123, 1]],
        columns=["system_id", "entry_pdb_id", "source_tier", "chain_length", "major"],
    ).to_csv(tmp_path / "plinder-review.csv", index=False)
    pd.DataFrame(
        [["2ABC_ABC", "primary_review", 100], ["3ABC_DEF", "unresolved", 234]],
        columns=["source_id", "tier", "declared_positions"],
    ).to_csv(tmp_path / "pocket-review-tiers.csv", index=False)
    pd.DataFrame(
        [
            [system, "B", "XYZ", ["1.A"], "1", 1],
            ["2abc__1__1.A__1.B_1.C", "B", "ZZZ", ["1.A"], "1", 1],
            ["2abc__1__1.A__1.B_1.C", "C", "ABC", ["1.A"], "1", 1],
        ],
        columns=[
            "system_id",
            "ligand_asym_id",
            "ligand_ccd_code",
            "system_protein_chains_asym_id",
            "system_biounit_id",
            "ligand_instance",
        ],
    ).to_parquet(tmp_path / "annotation_identity.parquet")
    for name in overlap.PROTEIN:
        pd.DataFrame(
            [[entry, "A", entry, "A"] for entry in ["1abc", "2abc", "3abc"]],
            columns=["entry_pdb_id", "chain_asym_id", "representative_entry_pdb_id", "representative_chain_asym_id"],
        ).to_parquet(tmp_path / f"{name}.parquet")
    pd.DataFrame(
        [["1abc", 1], ["2abc", 2], ["3abc", 1]], columns=["entry_pdb_id", "source_mmcif_major_revision"]
    ).to_parquet(tmp_path / "entry_sources.parquet")
    pd.DataFrame(
        {"ligand_id": ["1abc__1__1.B", "2abc__1__1.C"], **{key: ["group", "group"] for key in overlap.CLUSTERS}}
    ).to_parquet(tmp_path / "ligand_clusters.parquet")
    return tmp_path


def test_history_uses_specific_ligand_and_preserves_missing_evidence(inputs):
    rows = overlap.load_labels(inputs, inputs)
    assert len(rows) == 3
    assert rows.loc["2ABC_ABC", "ligand_id"] == "2abc__1__1.C"
    assert rows.loc["2ABC_ABC", "review_major"] == 1
    assert rows.loc["2ABC_ABC", "release_major"] == 2
    assert rows.loc["2ABC_ABC", "joint_50"] == "1abc__1__1.A__1.B"
    assert rows.loc["3ABC_DEF", "sequence"] == "3abc.A"
    assert rows.loc["3ABC_DEF", "pocket_50"] == ""
    assert rows.loc["3ABC_DEF", "joint_50"] == "3ABC_DEF"


def test_ambiguous_historical_component_fails(inputs):
    path = inputs / "annotation_identity.parquet"
    df = pd.read_parquet(path)
    df.loc[1, "ligand_ccd_code"] = "ABC"
    df.to_parquet(path)
    with pytest.raises(pd.errors.MergeError):
        overlap.load_labels(inputs, inputs)


def test_inconsistent_chain_fails(inputs):
    path = inputs / "structure.parquet"
    df = pd.read_parquet(path)
    df.loc[0, "chain_asym_id"] = "B"
    df.to_parquet(path)
    with pytest.raises(ValueError, match="inconsistent protein chain"):
        overlap.load_labels(inputs, inputs)
