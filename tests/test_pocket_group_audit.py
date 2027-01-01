import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("pandas")
from benchmarks.pocket_group_audit import pair_counts, partition  # noqa: E402


def test_partition_uses_labels_and_explicit_edges_transitively():
    rows = {
        "z": {"entry": "E1"},
        "b": {"ccd": "LIG"},
        "a": {"ccd": "LIG"},
        "free": {"entry": "E2"},
    }

    assert partition(rows, ("entry", "ccd"), [("z", "b")]) == {
        "z": "a",
        "b": "a",
        "a": "a",
        "free": "free",
    }


def test_partition_ignores_missing_and_blank_labels_and_rejects_unknown_edges():
    rows = {"a": {"entry": ""}, "b": {}, "c": {"entry": ""}}
    assert partition(rows, ("entry",), []) == {"a": "a", "b": "b", "c": "c"}

    with pytest.raises(ValueError):
        partition(rows, ("entry",), [("a", "unknown")])


def test_pair_counts_prioritize_shared_labels_then_explicit_edges_and_indirect_paths():
    rows = {
        "a": {"entry": "E1", "ccd": "A"},
        "b": {"entry": "E1", "ccd": "B"},
        "c": {"entry": "E2", "ccd": "C"},
        "d": {"entry": "E2", "ccd": "D"},
    }
    links = [("a", "b"), ("a", "c")]

    assert pair_counts(rows, ("entry", "ccd"), links, set(rows)) == {
        "pairs": 6,
        "shared_label": 2,
        "explicit_only": 1,
        "indirect": 3,
        "disconnected": 0,
    }


def test_pair_counts_missing_labels_and_field_namespaces_do_not_connect():
    rows = {"a": {"entry": "SAME"}, "b": {"ccd": "SAME"}, "c": {"entry": ""}}

    assert pair_counts(rows, ("entry", "ccd"), [], {"a", "b", "c"}) == {
        "pairs": 3,
        "shared_label": 0,
        "explicit_only": 0,
        "indirect": 0,
        "disconnected": 3,
    }


def test_pair_counts_only_counts_unordered_pairs_in_focus():
    rows = {"a": {"entry": "E"}, "bridge": {"entry": "E"}, "b": {"ccd": "B"}}

    assert pair_counts(rows, ("entry", "ccd"), [("bridge", "b")], {"a", "b"}) == {
        "pairs": 1,
        "shared_label": 0,
        "explicit_only": 0,
        "indirect": 1,
        "disconnected": 0,
    }


def test_ablation_keeps_primary_denominator_and_removes_bridge_endpoints():
    from benchmarks.pocket_group_audit import ReviewGraph, ablations

    graph = ReviewGraph(
        rows={"a": {"ccd": "L"}, "bridge": {"ccd": "L", "sequence": "X"}, "b": {"sequence": "X"}, "c": {}, "d": {}},
        direct={"a", "b", "c", "d"},
        primary={"a", "b", "c"},
        reviewed=[("b", "d")],
        expansion=[("c", "d")],
    )
    results = {(r["scope"], r["variant"]): r for r in ablations(graph)}
    assert results["full", "current"]["largest_primary"] == 3
    assert results["full", "current"]["original_connected_pairs"] == 3
    assert results["direct", "current"]["primary_groups"] == 2
    assert results["primary", "current"]["original_parts"] == 3
    assert results["primary", "current"]["explicit_edges"] == 0
    assert results["full", "without_reviewed_pairs"]["largest_original_part"] == 2
    assert results["full", "without_ccd"]["original_connected_pairs"] == 1
    assert results["full", "without_ligand_links"]["primary_groups"] == 3


def test_label_deletion_distinguishes_hubs_from_redundant_labels():
    from benchmarks.pocket_group_audit import ReviewGraph, label_effects

    rows = {
        "a": {"entry": "E", "ccd": "A"},
        "b": {"entry": "E", "ccd": "A", "structure": "S"},
        "c": {"structure": "S"},
        "d": {"entry": "F"},
        "e": {"entry": "F"},
    }
    graph = ReviewGraph(rows, set(rows), set(rows), [], [])
    effects = {r["field"]: r for r in label_effects(graph)}
    assert effects["entry"]["label"] == "E"
    assert effects["ccd"]["pairs_separated"] == 0
    assert effects["structure"]["pairs_separated"] == 2
    assert effects["structure"]["largest_original_part"] == 2
    assert effects["structure"]["primary_members"] == 2


def test_cutoff_diagnostics_count_separated_pairs_and_preserve_ledger():
    from benchmarks.pocket_group_audit import ReviewGraph, cutoff_report

    rows = {"a": {"pocket_50": "p"}, "b": {"pocket_50": "p"}, "c": {}}
    graph = ReviewGraph(rows, set(rows), set(rows), [], [("b", "c")])
    report = {(r["pocket"], r["ligand"], r["policy"]): r for r in cutoff_report(graph)}
    assert report[50, 70, "fixed_pairs"]["largest_primary"] == 3
    assert report[70, 70, "fixed_pairs"]["separated_shared_label_pairs"] == 1
    assert report[70, 70, "fixed_pairs"]["separated_explicit_edges"] == 0
    assert report[70, 70, "release"]["separated_explicit_edges"] == 1


def test_boundary_uses_current_system_ids_and_preserves_alternate_paths():
    from benchmarks.pocket_group_audit import ReviewGraph, boundary_pairs

    rows = {k: {"pocket_50": "same", "pocket_70": k} for k in "abcd"}
    graph = ReviewGraph(rows, set(rows), set("abc"), [("a", "d"), ("d", "b")], [], {"a": "3", "b": "1", "c": "2"})
    result = list(boundary_pairs(graph))
    assert [(r["system_a"], r["system_b"]) for r in result] == [("1", "2"), ("2", "3")]
    assert all(r["alternative_group_a"] != r["alternative_group_b"] for r in result)
