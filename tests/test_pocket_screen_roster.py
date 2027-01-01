from types import SimpleNamespace

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("rdkit")
from benchmarks import screen_roster  # noqa: E402
from benchmarks.screen_policy import load_policy  # noqa: E402


def _tables(*, ligand_rows=None):
    metadata = pd.DataFrame(
        [["1abc", [562], "monomeric", "X-RAY DIFFRACTION", 2.0]],
        columns=[
            "entry_pdb_id",
            "entry_source_taxonomy_ids",
            "entry_oligomeric_state",
            "entry_determination_method",
            "entry_resolution",
        ],
    )
    chains = pd.DataFrame([["1abc", "protein", 120]], columns=["entry_pdb_id", "chain_receptor_type", "chain_length"])
    ligand_rows = ligand_rows or [("LIG", True)]
    annotations = pd.DataFrame(
        [["1abc", "sys1", "protein", 1, len(ligand_rows), 0, True, proper, 8, ccd] for ccd, proper in ligand_rows],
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
            "ligand_ccd_code",
        ],
    )
    revisions = pd.DataFrame(
        [["1abc", 1, 2]],
        columns=["entry_pdb_id", "source_mmcif_major_revision", "source_mmcif_minor_revision"],
    )
    return metadata, chains, annotations, revisions


def test_classify_routes_valid_nonhuman_and_component_review_systems():
    ledger, selected = screen_roster.classify(_tables(ligand_rows=[("LIG", True), ("HOH", False)]), load_policy())

    assert ledger.loc["sys1", "route"] == "manual"
    assert ledger.loc["sys1", "reason"] == "component_review"
    assert selected.loc["sys1", "taxonomy"] == "other_single"
    assert selected.loc["sys1", "component_review"]
    assert selected.ligand_ccd_code.tolist() == ["LIG"]


def test_classify_excludes_system_without_exactly_one_proper_ligand():
    ledger, selected = screen_roster.classify(_tables(ligand_rows=[("LIG", True), ("ABC", True)]), load_policy())

    assert ledger.loc["sys1", "route"] == "excluded"
    assert ledger.loc["sys1", "reason"] == "proper_ligand_count"
    assert selected.empty


def _option(system, ccd, *, assembly="1", protein="1.A", ligand="1.B"):
    return SimpleNamespace(
        system_id=system,
        ligand_ccd_code=ccd,
        system_biounit_id=assembly,
        system_protein_chains_asym_id=[protein],
        ligand_instance=int(ligand.split(".")[0]),
        ligand_asym_id=ligand.split(".")[1],
    )


def test_resolve_requires_unique_ccd_and_exact_interface():
    options = [_option("sys1", "LIG"), _option("sys2", "ABC", assembly="2")]

    assert screen_roster.resolve(options, "LIG", None) == ("sys1", "")
    assert screen_roster.resolve(options, "LIG", ("1", "1.A", "1.B")) == ("sys1", "")
    assert screen_roster.resolve(options, "MISS", None) == ("", "ligand_mismatch")
    assert screen_roster.resolve([], "LIG", None) == ("", "missing_identity")
    assert screen_roster.resolve(options, "LIG", ("2", "1.A", "1.B")) == ("", "interface_mismatch")


def test_resolve_holds_ambiguous_ccd_matches():
    options = [_option("sys1", "LIG"), _option("sys2", "LIG", assembly="2")]

    assert screen_roster.resolve(options, "LIG", None) == ("", "ambiguous_identity")


def test_roster_deduplicates_named_matches_to_one_system(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    identity = pd.DataFrame(
        [["1abc", "sys1", "1", ["1.A"], 1, "B", "LIG", True]],
        columns=[
            "entry_pdb_id",
            "system_id",
            "system_biounit_id",
            "system_protein_chains_asym_id",
            "ligand_instance",
            "ligand_asym_id",
            "ligand_ccd_code",
            "ligand_is_proper",
        ],
    )
    identity.to_parquet(sources / "annotation_table.parquet", index=False)
    monkeypatch.setattr(screen_roster, "_inputs", lambda root: _tables())
    monkeypatch.setattr(
        screen_roster,
        "named_rosters",
        lambda root: iter(
            [
                ("posebusters", "first", "1abc", "LIG", None),
                ("astex", "second", "1abc", "LIG", None),
            ]
        ),
    )

    records, candidates = screen_roster.roster(tmp_path, load_policy())

    named = records[records.source.isin(["posebusters", "astex"])].set_index("source")
    assert named.loc["posebusters", "route"] == "direct"
    assert named.loc["astex", "route"] == "duplicate"
    assert [candidate.system_id for candidate in candidates] == ["sys1"]


def _identity(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "entry_pdb_id",
            "system_id",
            "system_biounit_id",
            "system_protein_chains_asym_id",
            "ligand_instance",
            "ligand_asym_id",
            "ligand_ccd_code",
            "ligand_is_proper",
        ],
    )


def test_named_ccd_not_selected_as_proper_ligand_is_manual(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    _identity(
        [
            ["1abc", "sys1", "1", ["1.A"], 1, "B", "PRO", True],
            ["1abc", "sys1", "1", ["1.A"], 1, "C", "NAM", False],
        ]
    ).to_parquet(sources / "annotation_table.parquet", index=False)
    monkeypatch.setattr(screen_roster, "_inputs", lambda root: _tables(ligand_rows=[("PRO", True), ("NAM", False)]))
    monkeypatch.setattr(
        screen_roster, "named_rosters", lambda root: iter([("posebusters", "named", "1abc", "NAM", None)])
    )

    records, candidates = screen_roster.roster(tmp_path, load_policy())

    named = records[(records.source == "posebusters")].iloc[0]
    assert named.route == "manual"
    assert candidates == []


def test_ambiguous_named_entry_with_only_metadata_failures_is_excluded(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    tables = list(_tables())
    annotations = tables[2].copy()
    annotations.loc[:, "system_id"] = "sys2"
    annotations.loc[:, "system_pass_validation_criteria"] = False
    second = annotations.copy()
    second.loc[:, "system_id"] = "sys3"
    tables[2] = pd.concat([annotations, second], ignore_index=True)
    monkeypatch.setattr(screen_roster, "_inputs", lambda root: tuple(tables))
    _identity(
        [
            ["1abc", "sys2", "1", ["1.A"], 1, "B", "LIG", True],
            ["1abc", "sys3", "1", ["1.A"], 1, "C", "LIG", True],
        ]
    ).to_parquet(sources / "annotation_table.parquet", index=False)
    monkeypatch.setattr(
        screen_roster, "named_rosters", lambda root: iter([("posebusters", "ambiguous", "1abc", "LIG", None)])
    )

    records, candidates = screen_roster.roster(tmp_path, load_policy())

    named = records[records.source == "posebusters"].iloc[0]
    assert named.route == "excluded"
    assert "ambiguous_identity" in named.reason
    assert "source_validation" in named.reason
    assert candidates == []
