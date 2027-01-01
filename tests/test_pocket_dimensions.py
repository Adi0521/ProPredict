import pytest

pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("rdkit")
from benchmarks.pocket_dimensions import dimensions  # noqa: E402
from benchmarks.pocket_group_audit import ReviewGraph  # noqa: E402


def _graph():
    rows = {
        "a": {"entry": "E1", "sequence": "S1", "structure": "X1", "pocket_50": "P1", "ccd": "C1", "ligand_70": "L1"},
        "history": {
            "entry": "E2",
            "sequence": "S1",
            "structure": "X2",
            "pocket_50": "PH",
            "ccd": "CH",
            "ligand_70": "LH",
        },
        "b": {"entry": "E2", "sequence": "S2", "structure": "X2", "pocket_50": "P2", "ccd": "C2", "ligand_70": "L2"},
        "c": {"entry": "E3", "sequence": "S3", "structure": "X3", "pocket_50": "P1", "ccd": "C3", "ligand_70": "L3"},
    }
    return ReviewGraph(
        rows, {"a", "b", "c"}, {"a", "b", "c"}, [], [("b", "c")], {"a": "sys-a", "b": "sys-b", "c": "sys-c"}
    )


def test_dimensions_use_distinct_grouping_rules_with_historical_bridges():
    result = dimensions(_graph())

    assert result.index.tolist() == ["sys-a", "sys-b", "sys-c"]
    assert result.loc["sys-a", "protein"] == result.loc["sys-b", "protein"]
    assert result.loc["sys-a", "protein"] != result.loc["sys-c", "protein"]
    assert result.loc["sys-a", "pocket"] == result.loc["sys-c", "pocket"]
    assert result.loc["sys-a", "pocket"] != result.loc["sys-b", "pocket"]
    assert result.loc["sys-a", "receptor"] == result.loc["sys-b", "receptor"] == result.loc["sys-c", "receptor"]


def test_explicit_links_apply_only_to_ligand_and_joint_dimensions():
    result = dimensions(_graph())

    assert result.loc["sys-b", "ligand"] == result.loc["sys-c", "ligand"]
    assert result.loc["sys-a", "ligand"] != result.loc["sys-b", "ligand"]
    assert result.loc["sys-a", "joint"] == result.loc["sys-b", "joint"] == result.loc["sys-c", "joint"]


def test_alias_mapping_and_output_are_deterministic():
    graph = _graph()
    first = dimensions(graph)
    graph.rows = dict(reversed(list(graph.rows.items())))
    graph.expansion = list(reversed(graph.expansion))

    pd.testing.assert_frame_equal(first, dimensions(graph))


@pytest.mark.parametrize("mutation", ["missing_label", "duplicate_system_id"])
def test_rejects_invalid_direct_aliases_or_labels(mutation):
    graph = _graph()
    if mutation == "missing_label":
        graph.rows["a"]["pocket_50"] = ""
    else:
        graph.system_ids["b"] = graph.system_ids["a"]

    with pytest.raises(ValueError):
        dimensions(graph)


def test_reference_set_is_explicit_and_does_not_include_itself():
    from benchmarks.pocket_dimensions import relative_overlap

    table = dimensions(_graph()).assign(source="example")
    report = relative_overlap(table, ["sys-b"])
    assert report.index.tolist() == ["sys-a", "sys-c"]
    assert report.loc["sys-a", "protein_overlap"]
    assert not report.loc["sys-a", "pocket_overlap"]
    assert not report.loc["sys-a", "ligand_overlap"]
    assert report.loc["sys-a", "joint_overlap"]
    for invalid in ([], ["missing"]):
        with pytest.raises(ValueError):
            relative_overlap(table, invalid)


def test_matching_avoids_greedy_trap_and_counts_repeated_pairs_once():
    from benchmarks.pocket_dimensions import distinct_capacity

    rows = pd.DataFrame([("a", "x"), ("a", "y"), ("b", "x"), ("b", "x")], columns=["receptor", "ligand"])
    assert distinct_capacity(rows) == distinct_capacity(rows.iloc[::-1]) == 2
    assert distinct_capacity(rows.iloc[:0]) == 0
    with pytest.raises(ValueError):
        distinct_capacity(rows.assign(ligand=""))


def test_reserving_a_joint_group_costs_all_its_primary_rows():
    from benchmarks.pocket_dimensions import feasibility

    rows = pd.DataFrame(
        [
            ("a", "x", "1", "standard"),
            ("b", "y", "1", "standard"),
            ("a", "y", "1", "construct"),
            ("c", "z", "2", "tag_only"),
            ("d", "w", "3", "component"),
        ],
        columns=["receptor", "ligand", "joint", "priority"],
    )
    cases = {(r["scope"], r["review"]): r for r in feasibility(rows, 2)}
    assert cases["all", "standard"]["distinct_receptor_and_ligand"] == 2
    assert cases["all", "standard"]["max_remaining_if_one_per_joint"] == ""
    assert cases["all", "standard_or_tag"]["max_remaining_if_one_per_joint"] == 1
    assert cases["all", "all_primary"]["max_remaining_if_one_per_joint"] == 3
    assert cases["outside_largest", "standard"]["systems"] == 0


def test_outside_review_keeps_alternatives_and_preserves_source_order(tmp_path, monkeypatch):
    from benchmarks import pocket_dimensions as audit

    monkeypatch.setattr(audit, "ROOT", tmp_path)
    path = tmp_path / "pocket-unified-queue.csv"
    path.write_text("system_id,review_group,order\na,1a,1\nb,1a,2\nc,1a,4\nd,2b,5\ne,2b,3\n")
    table = pd.DataFrame({"joint": ["1a", "1a", "1a", "2b", "2b"]}, index=list("abcde"))
    remaining = audit.outside_review(table)
    assert remaining.system_id.tolist() == ["e", "d"]
    assert remaining.original_order.tolist() == [3, 5]
    assert remaining.index.tolist() == [1, 2]
    with pytest.raises(ValueError):
        audit.outside_review(table.iloc[:-1])
