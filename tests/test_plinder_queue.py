import zipfile

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
from benchmarks.plinder_queue import load_queue, review_routes  # noqa: E402


def _write_inputs(root, *, duplicate_system=False):
    root.mkdir(parents=True)
    pd.DataFrame(
        [
            ["1abc", [9606], "monomeric", "X-RAY DIFFRACTION", 2.0],
            ["2def", [9606], "monomeric", "X-RAY DIFFRACTION", 2.0],
            ["3ghi", [562], "monomeric", "X-RAY DIFFRACTION", 2.0],
            ["4jkl", [9606], "dimeric", "X-RAY DIFFRACTION", 2.0],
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
        [["1abc", "protein", 120], ["2def", "protein", 200], ["3ghi", "protein", 150], ["4jkl", "protein", 190]],
        columns=["entry_pdb_id", "chain_receptor_type", "chain_length"],
    ).to_parquet(root / "entry_chains.selected.parquet", index=False)
    annotation_rows = [
        ["1abc", "1abc__sys1", "protein", 1, 1, 0, True, True, 8.0],
        ["1abc", "1abc__sys2", "protein", 1, 1, 0, True, True, 10.0],
        ["2def", "2def__sys1", "protein", 1, 1, 0, True, True, 12.0],
        ["3ghi", "3ghi__sys1", "protein", 1, 1, 0, True, True, 11.0],
        ["4jkl", "4jkl__sys1", "protein", 1, 1, 0, True, True, 9.0],
    ]
    if duplicate_system:
        annotation_rows.append(annotation_rows[0])
    pd.DataFrame(
        annotation_rows,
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
        [["1abc", 1, 2], ["2def", 2, 3], ["3ghi", 1, 1], ["4jkl", 1, 4]],
        columns=["entry_pdb_id", "source_mmcif_major_revision", "source_mmcif_minor_revision"],
    ).to_parquet(root / "entry_sources.parquet", index=False)
    with zipfile.ZipFile(root.parent / "posebusters.zip", "w") as archive:
        archive.writestr("posebusters_benchmark_set_ids.txt", "2DEF_LIG\n")
        archive.writestr("astex_diverse_set_ids.txt", "")
    pd.DataFrame({"pdb_id": ["4jkl-assembly1"]}).to_csv(root / "foldbench.csv", index=False)


def test_loads_every_matching_system_and_preserves_metadata(tmp_path):
    root = tmp_path / "sources"
    _write_inputs(root)

    result = load_queue(root)

    assert result.columns.tolist() == [
        "entry_pdb_id",
        "system_id",
        "ligand_num_heavy_atoms",
        "chain_length",
        "source_mmcif_major_revision",
        "source_mmcif_minor_revision",
    ]
    assert result["system_id"].tolist() == ["1abc__sys1", "1abc__sys2"]
    assert result["entry_pdb_id"].nunique() == 1
    assert result["chain_length"].tolist() == [120, 120]
    assert result["source_mmcif_major_revision"].tolist() == [1, 1]
    assert result["source_mmcif_minor_revision"].tolist() == [2, 2]


def test_rejects_duplicate_system_ids(tmp_path):
    root = tmp_path / "sources"
    _write_inputs(root, duplicate_system=True)

    with pytest.raises(ValueError, match="unique.*system_id"):
        load_queue(root)


def test_extra_nonprotein_chain_disqualifies_entry(tmp_path):
    root = tmp_path / "sources"
    _write_inputs(root)
    path = root / "entry_chains.selected.parquet"
    frame = pd.read_parquet(path)
    frame.loc[len(frame)] = ["1abc", "dna", 18]
    frame.to_parquet(path, index=False)
    assert load_queue(root).empty


def test_missing_revision_does_not_silently_reduce_denominator(tmp_path):
    root = tmp_path / "sources"
    _write_inputs(root)
    path = root / "entry_sources.parquet"
    pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="missing source revision"):
        load_queue(root)


def test_review_routes_retains_nonhuman_and_leaves_historical_queue_unchanged(tmp_path):
    root = tmp_path / "sources"
    _write_inputs(root)

    routed = review_routes(root).set_index("system_id")
    assert routed.loc["3ghi__sys1", "taxonomy"] == "other_single"
    assert routed.loc["3ghi__sys1", "route"] == "source_review"
    assert "3ghi__sys1" not in set(load_queue(root).system_id)
    assert set(load_queue(root).system_id) == {"1abc__sys1", "1abc__sys2"}


def test_review_routes_holds_ambiguous_taxonomy_and_multichain_monomer(tmp_path):
    root = tmp_path / "sources"
    _write_inputs(root)
    path = root / "entry_metadata.parquet"
    metadata = pd.read_parquet(path)
    metadata["entry_source_taxonomy_ids"] = [[9606, 562], [9606], [562], [9606]]
    metadata.to_parquet(path, index=False)
    assert review_routes(root).set_index("system_id").loc["1abc__sys1", "route"] == "manual_review"
    path = root / "entry_chains.selected.parquet"
    chains = pd.read_parquet(path)
    chains.loc[len(chains)] = ["1abc", "protein", 121]
    chains.to_parquet(path, index=False)

    routed = review_routes(root).set_index("system_id")
    assert routed.loc["1abc__sys1", "taxonomy"] == "mixed_or_missing"
    assert routed.loc["1abc__sys1", "route"] == "manual_review"
    assert bool(routed.loc["1abc__sys1", "assembly_review"])
    assert pd.isna(routed.loc["1abc__sys1", "chain_length"])


def test_review_routes_excludes_entries_with_nonprotein_chains(tmp_path):
    root = tmp_path / "sources"
    _write_inputs(root)
    path = root / "entry_chains.selected.parquet"
    chains = pd.read_parquet(path)
    chains.loc[len(chains)] = ["1abc", "dna", 18]
    chains.to_parquet(path, index=False)

    assert not review_routes(root).system_id.str.startswith("1abc").any()


def test_review_routes_distinguishes_ligand_component_ambiguity(tmp_path):
    root = tmp_path / "sources"
    _write_inputs(root)

    path = root / "annotation_table.review.parquet"
    annotations = pd.read_parquet(path)
    annotations.loc[annotations.system_id == "1abc__sys1", "system_num_ligand_chains"] = 2
    annotations.to_parquet(path, index=False)
    assert "1abc__sys1" not in set(review_routes(root).system_id)
    second_ligand = annotations.loc[annotations.system_id == "1abc__sys1"].copy()
    second_ligand["ligand_is_proper"] = False
    annotations = pd.concat([annotations, second_ligand], ignore_index=True)
    annotations.to_parquet(path, index=False)
    routed = review_routes(root).set_index("system_id")
    assert bool(routed.loc["1abc__sys1", "component_review"])
    assert routed.loc["1abc__sys1", "route"] == "manual_review"

    annotations.loc[annotations.system_id == "1abc__sys1", "ligand_is_proper"] = True
    annotations.to_parquet(path, index=False)
    assert "1abc__sys1" not in set(review_routes(root).system_id)


@pytest.mark.parametrize(
    "changes",
    [
        {"ligand_num_heavy_atoms": None},
        {"system_pass_validation_criteria": False},
        {"system_num_covalent_ligands": 1},
    ],
)
def test_review_routes_excludes_incomplete_invalid_and_covalent_ligands(tmp_path, changes):
    root = tmp_path / "sources"
    _write_inputs(root)

    path = root / "annotation_table.review.parquet"
    frame = pd.read_parquet(path)
    for column, value in changes.items():
        frame.loc[frame.system_id == "1abc__sys1", column] = value
    frame.to_parquet(path, index=False)
    assert "1abc__sys1" not in set(review_routes(root).system_id)


@pytest.mark.parametrize(
    "column,value",
    [
        ("entry_resolution", 3.1),
        ("entry_resolution", 0.0),
        ("entry_oligomeric_state", "dimeric"),
        ("entry_determination_method", "NMR"),
    ],
)
def test_review_routes_preserves_monomer_xray_quality_gates(tmp_path, column, value):
    root = tmp_path / "sources"
    _write_inputs(root)
    path = root / "entry_metadata.parquet"
    frame = pd.read_parquet(path)
    frame.loc[frame.entry_pdb_id == "1abc", column] = value
    frame.to_parquet(path, index=False)
    assert not review_routes(root).system_id.str.startswith("1abc").any()
