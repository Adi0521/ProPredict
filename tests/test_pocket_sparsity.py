import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("rdkit")
from benchmarks.pocket_group_audit import ReviewGraph  # noqa: E402
from benchmarks.pocket_sparsity import bridge_effect, summarize  # noqa: E402


def test_same_anchor_for_each_subgroup_even_if_not_their_largest():
    table = pd.DataFrame(
        dict(
            joint=list("aaabb"),
            source_tier=["primary_review"] * 3 + ["unresolved"] * 2,
            source=list("xyyzz"),
            taxonomy=list("12345"),
            priority=["standard"] * 5,
        )
    )
    result = {(r["field"], r["value"]): r for r in summarize(table)}
    assert result["all", "all"]["outside"] == 2
    assert result["source", "z"]["outside_pct"] == 100
    assert result["source_tier", "primary_review"]["outside"] == 0
    with pytest.raises(ValueError):
        list(summarize(table.iloc[3:]))


def test_measure_only_primary_members_when_adding_bridge_rows():
    rows = {"a": {"entry": "A"}, "b": {"ccd": "B"}, "x": {"entry": "A", "ccd": "B"}, "y": {}}
    graph = ReviewGraph(rows, {"a", "b", "x"}, {"a", "b"}, [], [])
    results = list(bridge_effect(graph))
    assert [r["largest_piece"] for r in results] == [1, 2, 2]
    assert [r["fragments"] for r in results] == [2, 1, 1]
