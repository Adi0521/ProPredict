import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("rdkit")
pytest.importorskip("pyarrow")
from benchmarks.pocket_ligand_crossings import crossings  # noqa: E402


def _table(rows):
    return pd.DataFrame(rows, columns=["system_id", "ligand_50", "node"]).set_index("system_id")


def test_counts_cross_pool_pairs_and_ignores_unselected_rows():
    table = _table(
        [
            ("a", "cluster-a", 1),
            ("b", "cluster-a", 1),
            ("c", "cluster-a", 2),
            ("unused", "cluster-a", 3),
            ("solo", "cluster-z", 4),
        ]
    )
    assignment = {"a": "pilot", "b": "pilot", "c": "development", "solo": "pilot"}

    result = crossings(table, assignment)

    assert result.cluster.tolist() == ["cluster-a"]
    row = result.iloc[0]
    assert row.primary == 4
    assert row.selected == 3
    assert row.unique_nodes == 2
    assert row.cross_pairs == 2
    assert row.pilot == 2
    assert row.development == 1
    assert row.calibration == 0
    assert row.evaluation == 0


def test_same_node_repeated_within_pool_is_allowed():
    table = _table([("a", "L1", 1), ("b", "L1", 1), ("c", "L1", 2)])

    result = crossings(table, {"a": "pilot", "b": "pilot", "c": "evaluation"})

    assert result.loc[0, "unique_nodes"] == 2
    assert result.loc[0, "cross_pairs"] == 2


def test_no_crossing_labels_return_empty_result():
    table = _table([("a", "L1", 1), ("b", "L1", 2), ("c", "L2", 3)])

    result = crossings(table, {"a": "pilot", "b": "pilot", "c": "development"})

    assert result.empty
    assert result.columns.tolist() == [
        "cluster",
        "primary",
        "selected",
        "unique_nodes",
        "cross_pairs",
        "pilot",
        "development",
        "calibration",
        "evaluation",
    ]


def test_rejects_score_node_assigned_to_different_pools():
    table = _table([("a", "L1", 1), ("b", "L1", 1)])

    with pytest.raises(ValueError):
        crossings(table, {"a": "pilot", "b": "evaluation"})


@pytest.mark.parametrize(
    "table,assignment",
    [
        (_table([("a", "L1", 1)]), {"missing": "pilot"}),
        (_table([("a", "L1", 1)]), {"a": "unknown"}),
        (_table([("a", "", 1)]), {"a": "pilot"}),
        (_table([("a", "L1", None)]), {"a": "pilot"}),
    ],
)
def test_rejects_unknown_split_ids_or_missing_labels_and_score_nodes(table, assignment):
    with pytest.raises(ValueError):
        crossings(table, assignment)


def test_shortest_path_and_stronger_alternative_route_are_distinct():
    from scipy.sparse import csr_matrix

    from benchmarks.pocket_ligand_crossings import path_records

    table = _table([("a", "c", 0), ("b", "c", 2), ("bb", "c", 2)])
    table["ligand_ccd_code"] = ["one", "two", "two"]
    assignment = {"a": "pilot", "b": "calibration", "bb": "calibration"}
    # 0-1-2 is shortest at 50. At 60 the longer 0-3-4-2 still connects.
    edges = csr_matrix([[0, 50, 0, 60, 0], [50, 0, 51, 0, 0], [0, 51, 0, 0, 61], [60, 0, 0, 0, 62], [0, 0, 61, 62, 0]])
    (row,) = path_records(table, assignment, edges, {0, 2}, {(0, 2): 45})
    assert row["steps"] == 2 and row["node_path"] == "0|1|2"
    assert row["row_pairs"] == 2 and row["outside_nodes"] == "1"
    assert row["connected_60"] and not row["connected_65"]
    assert row["direct_score"] == 45
    with pytest.raises(ValueError, match="unexpected reviewed"):
        list(path_records(table, assignment, edges, {0, 1, 2}, {}))


def test_direct_scores_preserve_missing_and_validate_reciprocal(tmp_path):
    from benchmarks.ligand_link_audit import SCORES
    from benchmarks.pocket_ligand_crossings import direct_scores

    path = tmp_path / "edges.parquet"
    table = pd.DataFrame([[0, 1, 37.5], [1, 0, 37.5], [1, 2, 75], [2, 1, 75]], columns=SCORES)
    table.to_parquet(path, index=False)
    assert direct_scores(path, {0, 1, 3}, 4) == {(0, 1): 37.5, (1, 0): 37.5}
    table.iloc[1:].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="asymmetric"):
        direct_scores(path, {0, 1}, 4)


def test_c0_sensitivity_tracks_two_hop_rows_and_keeps_other_components_intact(monkeypatch):
    from scipy.sparse import csr_matrix

    from benchmarks import pocket_ligand_crossings as audit

    table = _table([("a", "c0", 0), ("b", "c0", 2), ("bb", "c0", 2), ("d", "c2", 3), ("e", "c2", 4)])
    # Node 1 is outside the roster. The two selected ligands become separate at 55.
    scores = csr_matrix([[0, 50, 0, 0, 0], [50, 0, 50, 0, 0], [0, 50, 0, 0, 0], [0, 0, 0, 0, 50], [0, 0, 0, 50, 0]])

    def sample(rows, *args, **kwargs):
        assert rows.at["d", "protected"] == rows.at["e", "protected"] == "c2"
        first = "calibration" if rows.at["a", "protected"] == rows.at["b", "protected"] else "pilot"
        return {"a": first, "b": "calibration", "bb": "calibration", "d": "development"}

    monkeypatch.setattr(audit, "solve", sample)
    monkeypatch.setattr(
        audit,
        "evaluate",
        lambda *args: dict(pilot_standard_or_tag=1, ligand_50_conflicts=1, current_conflicts=1, assignment_sha256="x"),
    )
    rows = list(audit.sensitivity(table, scores))
    assert [r["two_step_pairs"] for r in rows] == [0, 2, 2, 2, 2]
    assert rows[1]["selected_c0"] == 3
