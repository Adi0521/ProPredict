"""Measure how often records fall outside the same largest joint component."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from benchmarks.pocket_dimensions import dimensions, primary_table
from benchmarks.pocket_group_audit import frozen_graph, partition
from benchmarks.review_bridges import BASELINE


def summarize(evidence):
    primary = evidence[evidence.source_tier.eq("primary_review")]
    if primary.empty or not evidence.index.is_unique or evidence.joint.isna().any():
        raise ValueError("expected unique grouped records and at least one primary review")
    largest = primary.groupby("joint").size().idxmax()
    for field in ("all", "source_tier", "source", "taxonomy", "priority"):
        if field == "all":
            subsets = [("all", evidence)]
        elif field == "priority":
            subsets = primary.groupby(field)
        else:
            subsets = evidence.groupby(field)
        for value, rows in subsets:
            outside = rows[rows.joint.ne(largest)]
            yield dict(
                field=field,
                value=value,
                records=len(rows),
                outside=len(outside),
                outside_pct=round(100 * len(outside) / len(rows), 2),
                primary=rows.source_tier.eq("primary_review").sum(),
                primary_outside=outside.source_tier.eq("primary_review").sum(),
            )


def bridge_effect(graph):
    """Keep the original group as the anchor even if its members fragment."""
    full = partition(graph.rows, BASELINE, graph.links)
    counts = pd.Series([full[k] for k in sorted(graph.primary)]).value_counts()
    anchor = min(counts[counts.eq(counts.max())].index)
    members = {k for k in graph.primary if full[k] == anchor}
    for name, ids in (("primary", graph.primary), ("direct", graph.direct), ("full", graph.rows.keys())):
        rows = {k: graph.rows[k] for k in ids}
        links = [(a, b) for a, b in graph.links if a in rows and b in rows]
        groups = partition(rows, BASELINE, links)
        largest = pd.Series([groups[k] for k in sorted(members)]).value_counts().max()
        yield dict(
            scope=name,
            vertices=len(rows),
            primary=len(graph.primary),
            largest_piece=largest,
            other_primary=len(graph.primary) - largest,
            fragments=len({groups[k] for k in members}),
        )


def load(root):
    graph = frozen_graph(root)
    groups = dimensions(graph)
    primary = primary_table(graph, groups)
    evidence = pd.read_csv(root / "unified/results/evidence.csv", dtype=str, keep_default_na=False).set_index(
        "system_id", verify_integrity=True
    )
    if set(evidence.index) != set(groups.index) or not evidence.loc[primary.index, "source"].eq(primary.source).all():
        raise ValueError("source roster mismatch")
    return graph, evidence.join(groups).join(primary[["priority"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--bridges", action="store_true")
    args = parser.parse_args()
    graph, table = load(args.root)
    rows = bridge_effect(graph) if args.bridges else summarize(table)
    pd.DataFrame(rows).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
