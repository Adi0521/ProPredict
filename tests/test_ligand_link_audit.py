import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("scipy")
from benchmarks.ligand_link_audit import SCORES, audit, load_nodes, load_scores  # noqa: E402


def _graph(tmp_path, edges, size=5):
    path = tmp_path / "scores.parquet"
    pairs = edges + [(j, i, w) for i, j, w in edges]
    pd.DataFrame(pairs, columns=SCORES).to_parquet(path)
    return load_scores(path, size)


def _row(label, tier="primary_review", group="shared"):
    return dict(ligand_70=label, ligand_50=group, tier=tier)


def test_distinguish_paths_outside_review_and_strict_score_boundary(tmp_path):
    graph = _graph(tmp_path, [(0, 1, 50), (1, 2, 70), (2, 3, 65), (3, 4, 60)])
    rows = {"a": _row("a"), "b": _row("b"), "c": _row("b"), "d": _row("d")}
    metrics = audit(rows, {"a": 0, "b": 1, "c": 2, "d": 4}, graph)
    assert metrics["primary_release_70"] == 3
    assert metrics["primary_release_70_plus_reviewed_50"] == 2
    assert metrics["primary_release_50"] == 1
    assert metrics["band_row_pairs"] == 1
    assert metrics["bridge_pairs_with_2_primary_rows"] == 1


def test_duplicate_nodes_and_excluded_bridges(tmp_path):
    graph = _graph(tmp_path, [(0, 1, 51), (1, 2, 49)])
    rows = {
        "a": _row("a"),
        "b": _row("b", "unresolved"),
        "c": _row("c", group="other"),
        "d": _row("a", "sensitivity_review"),
    }
    rows["b"]["sequence"] = rows["c"]["sequence"] = "protein"
    metrics = audit(rows, {"a": 0, "b": 1, "c": 2, "d": 0}, graph)
    assert metrics["primary_release_70"] == 2
    assert metrics["primary_release_70_plus_reviewed_50"] == 1
    assert metrics["cross_starting_groups_row_pairs"] == 2
    assert metrics["cross_starting_groups_node_pairs"] == 1
    assert metrics["bridge_pairs_with_0_primary_rows"] == 1
    assert metrics["bridge_pairs_with_1_primary_rows"] == 1
    assert metrics["bridge_pairs_with_2_primary_rows"] == 0


def test_rejects_mismatch_with_published_components(tmp_path):
    graph = _graph(tmp_path, [(0, 1, 65)])
    with pytest.raises(ValueError, match="ligand_70"):
        audit({"a": _row("a"), "b": _row("a")}, {"a": 0, "b": 1}, graph)


@pytest.mark.parametrize("edges", [[(0, 1, 65)], [(0, 1, 65), (1, 0, 66)], [(0, 1, 65)] * 2])
def test_rejects_missing_or_inconsistent_reciprocal_score(tmp_path, edges):
    path = tmp_path / "scores.parquet"
    pd.DataFrame(edges, columns=SCORES).to_parquet(path)
    with pytest.raises(ValueError, match="reciprocal"):
        load_scores(path, 2)


def test_missing_annotation_stays_unlinked_and_ambiguous_mapping_fails(tmp_path):
    path = tmp_path / "annotation_table.parquet"
    rows = {"a": dict(_row("a"), ligand_id="key"), "b": dict(_row("", group=""), ligand_id="")}
    df = pd.DataFrame({"ligand_id": ["key", None], "ligand_smiles_id": [0, 1]})
    df.to_parquet(path)
    assert load_nodes(tmp_path, rows) == ({"a": 0}, 2)
    df.loc[1, "ligand_id"] = "key"
    df.to_parquet(path)
    with pytest.raises(ValueError, match="ambiguous"):
        load_nodes(tmp_path, rows)
