"""Report overlap by dimension while preserving the frozen joint partition for issue 13."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from benchmarks.ligand_series import ROOT
from benchmarks.pocket_group_audit import frozen_graph, partition
from benchmarks.review_bridges import BASELINE

FIELDS = {
    "protein": ("entry", "sequence", "structure"),
    "pocket": ("pocket_50",),
    "receptor": ("entry", "sequence", "structure", "pocket_50"),
    "ligand": ("entry", "ccd", "ligand_70"),
    "joint": BASELINE,
}


def dimensions(graph):
    """Compute each component over every vertex before projecting to current IDs."""
    ids = {}
    for key in graph.direct:
        system = graph.system_ids.get(key)
        if not system or not system.strip() or system in ids:
            raise ValueError("missing or duplicate system ID")
        if any(not (graph.rows[key].get(f) or "").strip() for f in BASELINE):
            raise ValueError("incomplete direct labels")
        ids[system] = key
    table = pd.DataFrame(index=pd.Index(sorted(ids), name="system_id"))
    for name, fields in FIELDS.items():
        links = graph.links if name in {"ligand", "joint"} else []
        labels = partition(graph.rows, fields, links)
        table[name] = [labels[ids[k]] for k in table.index]
    return table


def primary_table(graph, groups):
    queue = pd.read_csv(ROOT / "pocket-unified-queue.csv", dtype=str, keep_default_na=False).set_index(
        "system_id", verify_integrity=True
    )
    if set(queue.index) != {graph.system_ids[k] for k in graph.primary}:
        raise ValueError("primary membership has changed")
    table = queue[["source", "priority", "review_group"]].join(groups, validate="1:1")
    if not table.joint.eq(table.review_group).all():
        raise ValueError("joint partition differs from the frozen queue")
    return table.drop(columns="review_group").sort_index()


def coverage(table):
    standard = table.priority.eq("standard")
    largest = table.joint.value_counts().index[0]
    for name, subset in (
        ("primary", table),
        ("standard", table[standard]),
        ("standard_or_tag", table[standard | table.priority.eq("tag_only")]),
        ("largest_joint", table[table.joint.eq(largest)]),
        ("outside_largest", table[table.joint.ne(largest)]),
        *table.groupby("source", sort=True),
    ):
        yield dict(scope=name, systems=len(subset), **{k: subset[k].nunique() for k in FIELDS})


def relative_overlap(table, reference):
    """Report membership against an explicit comparison set, never presumed training data."""
    reference = set(reference)
    if not reference or not reference.issubset(table.index):
        raise ValueError("expected a nonempty known reference set")
    subset = table[~table.index.isin(reference)]
    out = subset[["source"]].copy()
    for name in FIELDS:
        out[name + "_overlap"] = subset[name].isin(table.loc[sorted(reference), name])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report", choices=("coverage", "members", "named"), default="coverage")
    args = parser.parse_args()
    graph = frozen_graph(args.root)
    groups = dimensions(graph)
    table = primary_table(graph, groups)
    if args.report == "coverage":
        pd.DataFrame(coverage(table)).to_csv(sys.stdout, index=False)
    elif args.report == "named":
        relative_overlap(table, table.index[table.source.eq("plinder")]).to_csv(sys.stdout)
    else:
        table.to_csv(sys.stdout)


if __name__ == "__main__":
    main()
