import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("rdkit")
from benchmarks.pocket_c0 import expand  # noqa: E402


def _paths(**overrides):
    row = {
        "cluster": "c0",
        "pool_a": "pilot",
        "pool_b": "evaluation",
        "ccd_a": "AAA",
        "ccd_b": "BBB",
        "row_pairs": 2,
        "node_path": "10|20|30",
        "steps": 2,
        "connected_65": True,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def _table(rows=None):
    rows = rows or [
        {"system_id": "a1", "node": 10, "ligand_ccd_code": "AAA", "ligand_50": "c0"},
        {"system_id": "a2", "node": 10, "ligand_ccd_code": "AAA", "ligand_50": "c0"},
        {"system_id": "unselected", "node": 10, "ligand_ccd_code": "AAA", "ligand_50": "c0"},
        {"system_id": "b1", "node": 30, "ligand_ccd_code": "BBB", "ligand_50": "c0"},
    ]
    return pd.DataFrame(rows).set_index("system_id")


def _assignment():
    return {"a1": "pilot", "a2": "pilot", "b1": "evaluation"}


def test_expands_distinct_systems_at_a_node_and_ignores_unselected_rows():
    result = expand(_paths(), _table(), _assignment())

    assert result.columns.tolist() == ["pair_id", "node_a", "node_b", "system_a", "system_b"]
    assert set(zip(result.system_a, result.system_b, strict=True)) == {("a1", "b1"), ("a2", "b1")}
    assert set(zip(result.node_a, result.node_b, strict=True)) == {(10, 30)}
    assert "unselected" not in set(result.system_a) | set(result.system_b)


def test_expansion_is_deterministic_when_table_rows_are_reordered():
    table = _table()

    first = expand(_paths(), table, _assignment())
    second = expand(_paths(), table.iloc[::-1], _assignment())

    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize(
    "path,table,assignment",
    [
        (_paths(node_path="10|20|31"), _table(), _assignment()),
        (_paths(ccd_a="ZZZ"), _table(), _assignment()),
        (_paths(pool_b="pilot"), _table(), _assignment()),
        (_paths(row_pairs=1), _table(), _assignment()),
        (_paths(cluster="other"), _table(), _assignment()),
        (_paths(steps=1), _table(), _assignment()),
        (_paths(connected_65=False, steps=3, node_path="10|20|21|30"), _table(), _assignment()),
    ],
)
def test_rejects_mismatched_or_nonfocus_path(path, table, assignment):
    with pytest.raises(ValueError):
        expand(path, table, assignment)


def test_rejects_duplicate_endpoint_node_pairs():
    paths = pd.concat([_paths(), _paths()], ignore_index=True)

    with pytest.raises(ValueError):
        expand(paths, _table(), _assignment())


def test_evidence_requires_exact_coverage_code_and_reason():
    from benchmarks.pocket_c0 import validate_evidence

    table = pd.DataFrame([dict(pair_id="C01", ccd_a="A", ccd_b="B")])
    calls = table.assign(evidence="feature", reason="common ring")
    validate_evidence(table, calls)
    for bad in (
        calls.iloc[:0],
        pd.concat([calls, calls]),
        calls.assign(ccd_b="Z"),
        calls.assign(reason=" "),
        calls.assign(evidence="unknown"),
    ):
        with pytest.raises(ValueError):
            validate_evidence(table, bad)


def test_common_graph_does_not_match_open_chains_to_ring_fragments():
    from rdkit import Chem

    from benchmarks.pocket_c0 import overlap

    ring = Chem.MolFromSmiles("C1CCCCC1")
    chain = Chem.MolFromSmiles("CCCC")
    assert overlap(ring, chain) == 0
    assert overlap(ring, ring) == 6


def test_incomplete_common_graph_is_a_hold(monkeypatch):
    from types import SimpleNamespace

    from benchmarks import pocket_c0 as audit

    monkeypatch.setattr(audit.rdFMCS, "FindMCS", lambda *args, **kwargs: SimpleNamespace(canceled=True))
    with pytest.raises(ValueError, match="incomplete"):
        audit.overlap(None, None)


def test_focus_counts_external_paths_only_between_distinct_observed_groups():
    from scipy.sparse import csr_matrix

    from benchmarks.pocket_c0_trial import focus_pairs

    # Nodes 2, 4, 5 are absent from the primary roster. 6 is outside c0.
    scores = csr_matrix(([50, 50, 65, 65, 65, 50], ([0, 2, 1, 4, 5, 6], [2, 1, 4, 5, 3, 2])), shape=(7, 7))
    scores = scores + scores.T
    table = pd.DataFrame(dict(node=[0, 1, 3, 6], observed=list("abcd"), ligand_50=["c0"] * 3 + ["c1"]))
    assert focus_pairs(table, scores) == {(0, 1), (1, 3)}
    table.loc[1, "observed"] = "a"
    assert focus_pairs(table, scores) == {(1, 3)}
    with pytest.raises(ValueError, match="observed groups"):
        focus_pairs(pd.concat([table, table.iloc[:1].assign(observed="x")]), scores)


def test_protection_links_repeated_nodes_and_transitive_neighbors():
    from benchmarks.pocket_c0_trial import protect

    table = pd.DataFrame(dict(node=[0, 0, 1, 2, 3, 4, 5], ligand_50=["c0"] * 5 + ["c1", "c1"]))
    groups = protect(table, {(0, 1), (1, 2)})
    assert groups.iloc[:4].nunique() == 1
    assert groups.iloc[4] != groups.iloc[0]
    assert groups.iloc[5:].tolist() == ["c1", "c1"]


def test_count_distinguishes_coassignment_from_omission():
    from benchmarks.pocket_c0_trial import count_pairs

    table = _table()
    pairs = {(10, 30)}
    assert count_pairs(table, {"a1": "p"}, pairs) == (set(), set())
    assert count_pairs(table, {"a1": "p", "b1": "p"}, pairs) == (pairs, set())
    assert count_pairs(table, {"a1": "p", "a2": "p", "b1": "q"}, pairs) == (pairs, pairs)
    with pytest.raises(ValueError, match="different pools"):
        count_pairs(table, {"a1": "p", "a2": "q"}, pairs)
