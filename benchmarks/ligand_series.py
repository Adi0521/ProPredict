"""Measure provisional ligand-series decisions against the fixed starting groups."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

from benchmarks.review_bridges import BASELINE, read_rows
from benchmarks.review_groups import connected_groups

ROOT = Path(__file__).resolve().parents[1] / "Process"
CATEGORIES = {"documented_derivative", "homolog", "shared_feature", "unresolved"}


def _read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def validate(rows, links, decisions):
    """Require an exact match of endpoints, depositions and starting groups."""
    groups = connected_groups(rows, BASELINE)
    calls = {d["pair_id"]: d for d in decisions}
    if len(calls) != len(decisions) or set(calls) != {link["pair_id"] for link in links}:
        raise ValueError("expected exactly one review per pair")
    deposits = defaultdict(set)
    observed = set()
    for link in links:
        key = link["pair_id"]
        pair = (link["row_a"], link["row_b"])
        if pair in observed or link["group_a"] == link["group_b"]:
            raise ValueError("repeated or within-group record pair")
        observed.add(pair)
        for side in ("a", "b"):
            row = link["row_" + side]
            if (
                groups[row] != link["group_" + side]
                or rows[row]["ccd"] != link["ccd_" + side]
                or rows[row]["ccd"] != calls[key]["ccd_" + side]
            ):
                raise ValueError("review endpoints differ from ledger")
            deposits[key, side].add(rows[row]["entry"].upper())
    for key, call in calls.items():
        if call["evidence"] not in CATEGORIES or not call["reason"].strip():
            raise ValueError("missing or invalid evidence")
        for side in ("a", "b"):
            if deposits[key, side] != set(call["depositions_" + side].split()):
                raise ValueError("review deposition mismatch")
    return groups


def count_primary(primary, links, accepted):
    """Count connected starting groups containing primary rows, retaining indirect paths."""
    adjacency = defaultdict(set)
    for link in links:
        if link["pair_id"] in accepted:
            a, b = link["group_a"], link["group_b"]
            adjacency[a].add(b)
            adjacency[b].add(a)
    seen = set()
    count = 0
    for start in primary:
        if start in seen:
            continue
        count += 1
        stack = [start]
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(adjacency[node] - seen)
    return count


def summary(root=ROOT):
    rows = read_rows(root / "pocket-overlap-labels.csv")
    links = _read(root / "pocket-ligand-pairs.csv")
    decisions = _read(root / "pocket-ligand-evidence.csv")
    groups = validate(rows, links, decisions)
    primary = {groups[i] for i, row in rows.items() if row["tier"] == "primary_review"}
    classes = defaultdict(set)
    for d in decisions:
        classes[d["evidence"]].add(d["pair_id"])
    supported = classes["documented_derivative"] | classes["homolog"]
    all_pairs = {d["pair_id"] for d in decisions}
    scenarios = {
        "starting_70": set(),
        "derivative_and_homolog": supported,
        "also_unresolved": supported | classes["unresolved"],
        "all_reviewed_links": all_pairs,
    }
    for key in sorted(classes["unresolved"]):
        scenarios["supported_plus_" + key] = supported | {key}
    for name, accepted in scenarios.items():
        yield {
            "scenario": name,
            "added_pairs": len(accepted),
            "primary_groups": count_primary(primary, links, accepted),
        }


if __name__ == "__main__":
    writer = csv.DictWriter(sys.stdout, fieldnames=["scenario", "added_pairs", "primary_groups"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary())
