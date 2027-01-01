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


def test_review_and_followup_cover_the_whole_expansion():
    def read(name):
        return pd.read_csv(expansion.AUDIT_DIR / name, keep_default_na=False).set_index(
            "system_id", verify_integrity=True
        )

    old = read("plinder-review.csv")
    source = read("plinder-expansion-review.csv")
    checks = read("plinder-expansion-checks.csv")
    assert len(source) == 2156 and source.entry_pdb_id.nunique() == 1940
    assert not set(source.entry_pdb_id) & set(old.entry_pdb_id)
    assert source.source_tier.value_counts().to_dict() == {
        "primary_review": 386,
        "sensitivity_review": 1292,
        "unresolved": 478,
    }
    assert source.source_tier.eq("unresolved").equals(source.blocking_reasons.ne(""))
    assert source.blocking_reasons.eq("missing_revision").sum() == 10
    primary = source[source.source_tier.eq("primary_review")]
    pd.testing.assert_series_equal(checks.review_notes, primary.review_notes)
    assert checks.terminal_route.eq("complete").equals(checks.observed.eq(primary.chain_length))
    assert checks.component_route.eq("component_hold").equals(checks.component_error.ne(""))
    standard = checks.component_route.eq("standard_review")
    assert (standard & checks.review_notes.eq("")).sum() == 17
    assert (
        standard & checks.review_notes.eq("terminal_missing") & checks.terminal_route.eq("tag_only_review")
    ).sum() == 5


def test_component_error_does_not_hide_an_independent_mapping_hold(tmp_path, monkeypatch):
    from benchmarks import plinder_expansion_checks as audit

    row = dict(entry_pdb_id="1abc", system_id="1abc__1__1.A__1.B", major=1, minor=2, review_notes="extra_hetero")
    monkeypatch.setattr(audit, "_deposit", lambda *args: {})

    def ambiguous(*args):
        raise ValueError("ambiguous")

    monkeypatch.setattr(audit, "component_record", ambiguous)
    monkeypatch.setattr(audit, "position_map", ambiguous)
    result = audit.check_record((row, None), tmp_path)
    assert result["component_route"] == "component_hold"
    assert result["terminal_route"] == "mapping_hold"
    assert result["component_error"] == result["mapping_error"] == "ambiguous"
