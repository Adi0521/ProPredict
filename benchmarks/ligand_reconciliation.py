"""Replay the second review without modifying original decisions or pilot assignments."""

import csv
import sys

from benchmarks.ligand_series import CATEGORIES, ROOT, _read, count_primary, validate
from benchmarks.review_bridges import read_rows


def _by_case(records):
    indexed = {r["case"]: r for r in records}
    if len(indexed) != len(records) or "" in indexed:
        raise ValueError("expected unique case labels")
    return indexed


def review_sets(decisions, packet, calls, reconciliation):
    """Check the unblinding key and apply only the reviewed changes."""
    cases = _by_case(packet)
    second = _by_case(calls)
    mapped = _by_case(reconciliation)
    if not cases or cases.keys() != second.keys() or cases.keys() != mapped.keys():
        raise ValueError("incomplete case coverage")
    first = {d["pair_id"]: d for d in decisions}
    if len({r["pair_id"] for r in reconciliation}) != len(mapped):
        raise ValueError("repeated pair mapping")
    original = {k for k, d in first.items() if d["evidence"] != "shared_feature"}
    reviewer, reconciled = original.copy(), original.copy()
    for label, case in cases.items():
        pair = mapped[label]["pair_id"]
        if pair not in first or first[pair]["evidence"] != "unresolved":
            raise ValueError("unexpected first-review pair")
        for side in ("a", "b"):
            if (
                case["entry_" + side] != first[pair]["depositions_" + side]
                or case["ccd_" + side] != first[pair]["ccd_" + side]
            ):
                raise ValueError("case endpoint mismatch")
        for active, decision in ((reviewer, second[label]["evidence"]), (reconciled, mapped[label]["assessment"])):
            if decision not in CATEGORIES:
                raise ValueError("unknown evidence class")
            if decision == "shared_feature":
                active.remove(pair)
    return {
        "first": original,
        "second": reviewer,
        "reconciled": reconciled,
        "retain_if_either_review_flags": original | reviewer,
    }


def summary(root=ROOT):
    rows = read_rows(root / "pocket-overlap-labels.csv")
    links = _read(root / "pocket-ligand-pairs.csv")
    decisions = _read(root / "pocket-ligand-evidence.csv")
    groups = validate(rows, links, decisions)
    primary = {groups[i] for i, row in rows.items() if row["tier"] == "primary_review"}
    scenarios = review_sets(
        decisions,
        _read(root / "pocket-ligand-blind-cases.csv"),
        _read(root / "pocket-ligand-second-calls.csv"),
        _read(root / "pocket-ligand-reconciliation.csv"),
    )
    for name, accepted in scenarios.items():
        yield {
            "scenario": name,
            "included_direct_pairs": len(accepted),
            "primary_groups": count_primary(primary, links, accepted),
        }


if __name__ == "__main__":
    writer = csv.DictWriter(
        sys.stdout, fieldnames=["scenario", "included_direct_pairs", "primary_groups"], lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(summary())
