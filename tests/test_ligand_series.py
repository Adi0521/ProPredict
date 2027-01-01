import csv

import pytest

from benchmarks.ligand_series import ROOT, count_primary, summary, validate


def test_excluded_group_can_connect_primary_groups_and_repeated_links_count_once():
    links = [
        dict(pair_id="a", group_a="x", group_b="middle"),
        dict(pair_id="b", group_a="middle", group_b="y"),
        dict(pair_id="c", group_a="y", group_b="middle"),
    ]
    primary = {"x", "y", "z"}
    assert count_primary(primary, links, {"a"}) == 3
    assert count_primary(primary, links, {"a", "b", "c"}) == 2


def test_evidence_must_cover_both_endpoints_and_each_pair_once():
    rows = {"x": dict(ccd="X", entry="1abc"), "y": dict(ccd="Y", entry="2abc")}
    links = [dict(pair_id="P01", row_a="x", row_b="y", ccd_a="X", ccd_b="Y", group_a="x", group_b="y")]
    decision = dict(
        pair_id="P01",
        ccd_a="X",
        ccd_b="Y",
        depositions_a="1ABC",
        depositions_b="2ABC",
        evidence="unresolved",
        reason="unclear",
    )
    assert validate(rows, links, [decision]) == {"x": "x", "y": "y"}
    for invalid in [[], [decision, decision], [dict(decision, ccd_a="Z")], [dict(decision, depositions_b="3ABC")]]:
        with pytest.raises(ValueError):
            validate(rows, links, invalid)


def test_committed_pairs_reproduce_previous_graph_audit():
    with (ROOT / "pocket-ligand-counts.csv").open() as stream:
        audit = {item["measure"]: int(item["count"]) for item in csv.DictReader(stream)}
    with (ROOT / "pocket-ligand-scenarios.csv").open() as stream:
        saved = list(csv.DictReader(stream))
    actual = list(summary())
    assert [{k: str(v) for k, v in row.items()} for row in actual] == saved
    results = {item["scenario"]: item for item in actual}
    assert results["starting_70"]["primary_groups"] == audit["primary_release_70"]
    assert results["all_reviewed_links"]["primary_groups"] == audit["primary_release_70_plus_reviewed_50"]
    assert results["all_reviewed_links"]["added_pairs"] == audit["cross_starting_groups_node_pairs"]
