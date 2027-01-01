import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("rdkit")
from benchmarks import plinder_expansion as expansion  # noqa: E402


def _records(rows):
    columns = [
        "system_id",
        "entry_pdb_id",
        "taxonomy",
        "route",
        "ligand_asym_id",
        "source_mmcif_major_revision",
        "source_mmcif_minor_revision",
    ]
    return pd.DataFrame(rows, columns=columns)


def _setup(tmp_path, monkeypatch, historical):
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    pd.DataFrame(historical, columns=["system_id", "entry_pdb_id"]).to_csv(
        audit_dir / "plinder-review.csv", index=False
    )
    monkeypatch.setattr(expansion, "AUDIT_DIR", audit_dir)


def test_filters_to_nonhuman_source_review_without_historical_overlap(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [("old", "1abc")])
    inputs = _records(
        [
            ("eligible", "2def", "other_single", "source_review", "B", 2, 4),
            ("human", "3ghi", "human", "source_review", "B", 1, 1),
            ("manual", "4jkl", "other_single", "manual_review", "B", 1, 1),
            ("mixed", "5mno", "mixed_or_missing", "source_review", "B", 1, 1),
        ]
    )
    monkeypatch.setattr(expansion, "load_records", lambda root, revised: inputs)

    assert expansion.expansion_records(tmp_path).system_id.tolist() == ["eligible"]


@pytest.mark.parametrize(
    "candidate,historical",
    [
        (("old", "2def", "other_single", "source_review", "B", 1, 1), [("old", "1abc")]),
        (("new", "1abc", "other_single", "source_review", "B", 1, 1), [("old", "1abc")]),
    ],
)
def test_rejects_overlap_with_historical_system_or_accession(tmp_path, monkeypatch, candidate, historical):
    _setup(tmp_path, monkeypatch, historical)
    monkeypatch.setattr(expansion, "load_records", lambda root, revised: _records([candidate]))

    with pytest.raises(ValueError):
        expansion.expansion_records(tmp_path)


def test_rejects_duplicate_system_ids(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [])
    row = ("same", "2def", "other_single", "source_review", "B", 1, 1)
    monkeypatch.setattr(expansion, "load_records", lambda root, revised: _records([row, row]))

    with pytest.raises(ValueError):
        expansion.expansion_records(tmp_path)


def test_rejects_conflicting_revisions_for_one_accession(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [])
    rows = [
        ("first", "2def", "other_single", "source_review", "B", 1, 2),
        ("second", "2def", "other_single", "source_review", "C", 2, 2),
    ]
    monkeypatch.setattr(expansion, "load_records", lambda root, revised: _records(rows))

    with pytest.raises(ValueError):
        expansion.expansion_records(tmp_path)


def test_allows_multiple_systems_in_one_entry_with_consistent_revision(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [])
    rows = [
        ("first", "2def", "other_single", "source_review", "B", 1, 2),
        ("second", "2def", "other_single", "source_review", "C", 1, 2),
    ]
    monkeypatch.setattr(expansion, "load_records", lambda root, revised: _records(rows))

    assert expansion.expansion_records(tmp_path).system_id.tolist() == ["first", "second"]


def test_extracts_only_the_requested_identity_and_rejects_conflicts(tmp_path):
    folder = tmp_path / "shards"
    folder.mkdir()
    shard = folder / "ab.parquet"
    rows = pd.DataFrame(
        [("1abc", "B", b"paired"), ("1abc", "C", b"other"), ("2abd", "B", b"unrelated")],
        columns=["pdb_id", "ligand_asym_id", "sdf"],
    )
    rows.to_parquet(shard)
    selected = pd.DataFrame({"entry_pdb_id": ["1abc", "1abc"], "ligand_asym_id": ["B", "B"]})
    expansion.extract_ligands(selected, tmp_path)
    expansion.extract_ligands(selected, tmp_path)
    path = tmp_path / "plinder-sdf" / "1abc_B.sdf"
    assert list(path.parent.iterdir()) == [path]
    assert path.read_bytes() == b"paired"

    pd.concat([rows, rows]).to_parquet(shard)
    with pytest.raises(ValueError, match="ambiguous"):
        expansion.extract_ligands(selected, tmp_path)
    rows.iloc[1:].to_parquet(shard)
    with pytest.raises(ValueError, match="missing"):
        expansion.extract_ligands(selected, tmp_path)
    rows.loc[0, "sdf"] = b"changed"
    rows.to_parquet(shard)
    with pytest.raises(ValueError, match="conflicting"):
        expansion.extract_ligands(selected, tmp_path)
    assert path.read_bytes() == b"paired"
