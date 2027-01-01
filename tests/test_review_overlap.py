import csv

import pytest

from benchmarks.review_overlap import compare, summary


def test_count_all_bridges_before_projecting_primary_groups():
    rows = {
        "new": dict(source="plinder", tier="primary_review", chain_length="264", family="a"),
        "old": dict(source="historical", tier="primary_review", chain_length="263", pocket="p"),
        "bridge": dict(source="historical", tier="unresolved", family="a", pocket="p"),
        "other": dict(source="plinder", tier="primary_review", chain_length="263"),
    }
    assert compare(rows, ("family", "pocket")) == {
        "all_groups": 2,
        "primary_groups": 2,
        "plinder_primary_groups": 2,
        "historical_primary_groups": 1,
        "shared_primary_groups": 1,
        "plinder_primary_groups_touching_any_history": 1,
        "long_primary_groups": 1,
        "largest_primary_group_rows": 2,
        "singleton_primary_groups": 1,
        "groups_if_primary_rows_only": 3,
    }


def test_rejects_duplicate_ids_and_inconsistent_stored_groups(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("row_id,joint_50\na,b\na,a\n")
    with pytest.raises(ValueError, match="unique"):
        list(summary(path))
    path.write_text("row_id,joint_50\na,b\n")
    with pytest.raises(ValueError, match="stored component"):
        list(summary(path))


def test_published_counts_reproduce_from_labels():
    from benchmarks.review_overlap import LABELS

    with LABELS.with_name("pocket-overlap-counts.csv").open() as stream:
        saved = list(csv.DictReader(stream))
    assert saved == [{k: str(v) for k, v in row.items()} for row in summary()]
