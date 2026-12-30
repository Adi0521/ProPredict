"""Measure how ligand_50 labels bridge baseline review components."""

import csv
import sys
from collections import defaultdict

from benchmarks.review_groups import EXACT, PROTEIN, connected_groups
from benchmarks.review_overlap import LABELS

FIXED = EXACT + PROTEIN + ("pocket_50",)
BASELINE = FIXED + ("ligand_70",)


def component_effects(rows):
    """Return ligand_50 bridge effects keyed by label, using every row as a node."""
    baseline = connected_groups(rows, BASELINE)
    primary_ids = {row_id for row_id, row in rows.items() if row.get("tier") == "primary_review"}
    primary_baselines = {baseline[row_id] for row_id in primary_ids}
    members_by_label = defaultdict(list)
    for row_id, row in rows.items():
        label = row.get("ligand_50", "")
        if label.strip():
            members_by_label[label].append(row_id)

    all_groups = connected_groups(rows, BASELINE + ("ligand_50",))
    all_primary_count = len({all_groups[row_id] for row_id in primary_ids})
    results = {}
    for label in sorted(members_by_label):
        members = members_by_label[label]
        touched_baseline = {baseline[row_id] for row_id in members}
        if len(touched_baseline) <= 1:
            continue

        touched_primary_count = len(touched_baseline & primary_baselines)
        without_label = {
            row_id: {**row, "ligand_50": ""} if row.get("ligand_50") == label else row for row_id, row in rows.items()
        }
        removed = connected_groups(without_label, BASELINE + ("ligand_50",))
        removed_primary_count = len({removed[row_id] for row_id in primary_ids})
        results[label] = {
            "component_label": label,
            "row_count": len(members),
            "baseline_groups_touched": len(touched_baseline),
            "baseline_groups_with_primary_rows": touched_primary_count,
            "primary_group_count_reduction_when_added_alone": max(0, touched_primary_count - 1),
            "primary_group_count_increase_when_removed_from_all": removed_primary_count - all_primary_count,
        }
    return results


def read_rows(path=LABELS):
    with path.open(newline="") as f:
        records = list(csv.DictReader(f))
    rows = {row["row_id"]: row for row in records}
    if not rows or "" in rows or len(rows) != len(records):
        raise ValueError("expected unique, nonempty review IDs")
    return rows


if __name__ == "__main__":
    results = component_effects(read_rows())
    columns = (
        "component_label",
        "row_count",
        "baseline_groups_touched",
        "baseline_groups_with_primary_rows",
        "primary_group_count_reduction_when_added_alone",
        "primary_group_count_increase_when_removed_from_all",
    )
    writer = csv.DictWriter(sys.stdout, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(results.values())
