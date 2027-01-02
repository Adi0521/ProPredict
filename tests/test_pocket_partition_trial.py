import pytest

pytest.importorskip("rdkit")
pytest.importorskip("scipy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
from benchmarks.pocket_partition_trial import audit  # noqa: E402


def _table():
    rows = []
    for system in "abcd":
        rows.append(
            {
                "system_id": system,
                "protein": f"protein-{system}",
                "pocket": f"pocket-{system}",
                "receptor": f"receptor-{system}",
                "ligand": f"ligand-{system}",
                "joint": f"joint-{system}",
                "ligand_50": f"broad-{system}",
                "priority": "standard",
            }
        )
    return pd.DataFrame(rows).set_index("system_id")


def _targets():
    return {"train": 2, "test": 2}


def test_counts_cross_split_joint_and_broad_ligand_groups():
    table = _table()
    table.loc[["a", "b"], "joint"] = "joint-ab"
    table.loc[["c", "d"], "joint"] = "joint-cd"
    table.loc[["a", "b"], "ligand_50"] = "broad-ab"
    table.loc[["c", "d"], "ligand_50"] = "broad-cd"

    result = audit(table, {"a": "train", "b": "test", "c": "train", "d": "test"}, _targets())

    assert result["current_conflicts"] == 2
    assert result["ligand_50_conflicts"] == 2


def test_shared_groups_within_one_split_are_allowed():
    table = _table()
    table.loc["b", ["protein", "pocket", "receptor", "ligand", "joint"]] = table.loc[
        "a", ["protein", "pocket", "receptor", "ligand", "joint"]
    ]

    result = audit(table, {"a": "train", "b": "train", "c": "test", "d": "test"}, _targets())

    assert result["current_conflicts"] == 0
    assert result["ligand_50_conflicts"] == 0


def test_shared_protein_across_splits_is_rejected():
    table = _table()
    table.loc[["a", "b"], "protein"] = "same-protein"

    with pytest.raises(ValueError):
        audit(table, {"a": "train", "b": "test", "c": "train", "d": "test"}, _targets())


def test_equal_text_in_different_fields_is_not_a_shared_group():
    table = _table()
    table.loc["a", "protein"] = "same-label"
    table.loc["b", "pocket"] = "same-label"

    result = audit(table, {"a": "train", "b": "test", "c": "train", "d": "test"}, _targets())

    assert result["current_conflicts"] == 0


@pytest.mark.parametrize(
    "assignment,targets",
    [
        ({"a": "train", "b": "train", "c": "test", "missing": "test"}, _targets()),
        ({"a": "train", "b": "train", "c": "test", "d": "unknown"}, _targets()),
        ({"a": "train", "b": "train", "c": "test"}, _targets()),
    ],
)
def test_rejects_unknown_ids_splits_and_count_mismatch(assignment, targets):
    with pytest.raises(ValueError):
        audit(_table(), assignment, targets)


def test_pilot_uses_distinct_endpoints_and_leaves_a_bridge_unused():
    from benchmarks.pocket_partition_trial import evaluate, solve

    t = _table()
    t.loc["b", "ligand"] = t.loc["a", "ligand"]
    t.loc["b", "receptor"] = t.loc["c", "receptor"]
    t.loc["b", "priority"] = "construct"
    targets = {"pilot": 2, "other": 1}
    assert solve(t, "ligand", 100, {"pilot": 4, "other": 1}) is None
    assignment = solve(t, "ligand", 100, targets)
    result = evaluate(t, assignment, "ligand", 100, targets)
    assert result["pilot_standard_or_tag"] == 2
    assert result["unselected"] == 1
    assert solve(t.iloc[::-1], "ligand", 100, targets) == assignment
    fixed = {"a": "pilot", "c": "other", "d": "pilot"}
    assert evaluate(t, fixed, "ligand", 100, targets)["excluded_bridges"] == 1
    with pytest.raises(ValueError, match="limit"):
        evaluate(t, {"a": "pilot", "b": "pilot", "d": "other"}, "ligand", 100, targets)


def test_broad_endpoints_cannot_be_split_and_repetition_cap_is_enforced():
    from benchmarks.pocket_partition_trial import solve

    rows = _table()
    rows["broad"] = "one"
    assert solve(rows, "broad", 100, {"pilot": 1, "other": 2}) is None
    rows.loc["a", "broad"] = "other"
    assert solve(rows, "broad", 50, {"pilot": 1, "other": 2}) is None
    assert solve(rows, "broad", 100, {"pilot": 1, "other": 2}) is not None


def test_observed_score_paths_keep_indirect_ligand_links_and_separate_raw_pairs():
    from scipy.sparse import csr_matrix

    from benchmarks.pocket_group_audit import ReviewGraph
    from benchmarks.pocket_partition_trial import observed_links

    rows = {k: dict(ligand_70=k, entry=k, ccd=k) for k in "abcd"}
    graph = ReviewGraph(rows, set(rows), set("acd"), [], [], {k: "id-" + k for k in rows})
    # b is not primary and connects a with c. d only has a score below 50.
    scores = csr_matrix([[0, 50, 0, 0], [50, 0, 63, 0], [0, 63, 0, 49], [0, 0, 49, 0]])
    nodes = {k: i for i, k in enumerate("abcd")}
    labels, pairs = observed_links(graph, nodes, scores)
    assert labels["id-a"] == labels["id-c"] != labels["id-d"]
    assert pairs == []
    graph.primary.add("b")
    _, pairs = observed_links(graph, nodes, scores)
    assert pairs == [("id-a", "id-b", 50), ("id-b", "id-c", 63)]
    with pytest.raises(ValueError, match="unmapped"):
        observed_links(graph, {"a": 0}, scores)


def test_keep_release_label_in_one_pool_without_changing_the_endpoint_cap():
    from benchmarks.pocket_partition_trial import solve

    t = _table()
    t["ligand_50"] = ["a", "a", "b", "c"]
    targets = {"pilot": 2, "other": 2}
    # Two distinct observed endpoints can still share one release component in a pool.
    result = solve(t, "ligand", 50, targets, exclusive_labels={"a"})
    assert result["a"] == result["b"]
    assert solve(t.assign(ligand_50="a"), "ligand", 100, targets, exclusive_labels={"a"}) is None
    with pytest.raises(ValueError, match="unknown protected"):
        solve(t, "ligand", 50, targets, exclusive_labels={"missing"})


def test_balance_minimizes_fraction_then_prefers_simple_pilot():
    from benchmarks.pocket_partition_trial import solve

    t = _table()
    # Keeping the repeated label would fill the later pool with that label.
    # A unique pilot choice can still leave a balanced pair if the repeated label is omitted.
    t.loc["e"] = ["protein-e", "pocket-e", "receptor-e", "ligand-e", "joint-e", "broad-e", "standard"]
    t["ligand_50"] = ["shared", "shared", "c", "d", "e"]
    t.loc[["a", "b"], "priority"] = "construct"
    chosen = solve(
        t, "ligand", 100, {"pilot": 1, "later": 2}, exclusive_labels={"shared", "c", "d", "e"}, minimize_share=True
    )
    pilot = [k for k, v in chosen.items() if v == "pilot"]
    later = [k for k, v in chosen.items() if v == "later"]
    assert t.loc[pilot, "priority"].eq("standard").all()
    assert t.loc[later, "ligand_50"].nunique() == 2


def test_required_record_is_taken_first_from_interchangeable_bucket():
    from benchmarks.pocket_partition_trial import solve

    table = _table()
    table.loc["d"] = table.loc["a"]
    targets = {"pilot": 1, "test": 1}
    chosen = solve(table, "ligand", 100, targets, required_ids={"d", "b"})
    assert set(chosen) == {"d", "b"}
    assert solve(table, "ligand", 100, targets, required_ids={"a", "d"}) is None
    with pytest.raises(ValueError, match="unknown required"):
        solve(table, "ligand", 100, targets, required_ids={"missing"})
