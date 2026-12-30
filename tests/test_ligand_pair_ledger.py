import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("scipy")
from scipy.sparse import csr_matrix  # noqa: E402

from benchmarks.ligand_pair_ledger import pair_ledger


def _edge(graph, a, b, score):
    graph[a, b] = score
    graph[b, a] = score


def test_ledger_duplicate_nodes_band_boundaries_and_deterministic_order():
    graph = csr_matrix((6, 6), dtype=float).tolil()
    _edge(graph, 0, 1, 50.5)
    _edge(graph, 0, 2, 69)
    _edge(graph, 1, 2, 70)
    _edge(graph, 3, 4, 65)
    rows = {
        "z": {"ccd": "ZZZ"},
        "a": {"ccd": "AAA"},
        "b": {"ccd": "BBB"},
        "c": {"ccd": "CCC"},
        "d": {"ccd": "DDD"},
        "e": {"ccd": "EEE"},
    }
    nodes = {"z": 0, "a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
    result = pair_ledger(rows, nodes, graph.tocsr())

    assert [(r["pair_id"], r["node_a"], r["node_b"], r["row_a"], r["row_b"], r["score"]) for r in result] == [
        ("P01", 0, 1, "a", "b", 50.5),
        ("P01", 0, 1, "z", "b", 50.5),
        ("P02", 0, 2, "a", "c", 69),
        ("P02", 0, 2, "z", "c", 69),
        ("P03", 3, 4, "d", "e", 65),
    ]
    assert result[0]["ccd_a"] == "AAA"
    assert result[0]["group_a"] == "a"


def test_ledger_excludes_same_baseline_group_and_rows_without_nodes():
    graph = csr_matrix((3, 3), dtype=int).tolil()
    _edge(graph, 0, 1, 60)
    rows = {
        "r1": {"entry": "same", "ccd": "A"},
        "r2": {"entry": "same", "ccd": "B"},
        "r3": {"ccd": "C"},
        "r4": {"ccd": "D"},
    }
    result = pair_ledger(rows, {"r1": 0, "r2": 1, "r3": 2}, graph.tocsr())
    assert result == []
