"""Report overlap by dimension while preserving the frozen joint partition for issue 13."""

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from benchmarks.ligand_series import ROOT
from benchmarks.pilot_manifest import PilotManifest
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
    largest = table.groupby("joint").size().idxmax()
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


def distinct_capacity(table):
    """Maximum number with no repeated receptor or ligand group. No split or selection."""
    if table.empty:
        return 0
    if table[["receptor", "ligand"]].isna().any().any() or table[["receptor", "ligand"]].eq("").any().any():
        raise ValueError("missing dimension for matching")
    receptor, left = pd.factorize(table.receptor, sort=True)
    ligand, right = pd.factorize(table.ligand, sort=True)
    matrix = coo_matrix(([1] * len(table), (receptor, ligand)), shape=(len(left), len(right))).tocsr()
    matched = maximum_bipartite_matching(matrix, perm_type="column")
    return int((matched >= 0).sum())


def feasibility(table, target):
    """Best-case capacity under the current joint boundaries, before eligibility checks."""
    if target < 1 or table.empty:
        raise ValueError("expected a positive target and nonempty roster")
    sizes = table.groupby("joint").size()
    largest = sizes.idxmax()
    for name, scope in (
        ("all", table),
        ("largest_only", table[table.joint.eq(largest)]),
        ("outside_largest", table[table.joint.ne(largest)]),
    ):
        for tier, subset in (
            ("standard", scope[scope.priority.eq("standard")]),
            ("standard_or_tag", scope[scope.priority.isin(["standard", "tag_only"])]),
            ("all_primary", scope),
        ):
            # One per joint group is stricter than distinct endpoints in the selected rows.
            available = sizes.loc[subset.joint.unique()].sort_values()
            remaining = len(table) - int(available.iloc[:target].sum()) if len(available) >= target else None
            yield dict(
                scope=name,
                review=tier,
                systems=len(subset),
                distinct_receptor_and_ligand=distinct_capacity(subset),
                joint_groups=len(available),
                target=target,
                max_remaining_if_one_per_joint=remaining if remaining is not None else "",
            )


def outside_review(table):
    """Keep the existing review order while deferring the largest joint component."""
    largest = table.groupby("joint").size().idxmax()
    queue = pd.read_csv(ROOT / "pocket-unified-queue.csv", keep_default_na=False).set_index(
        "system_id", verify_integrity=True
    )
    if not queue.review_group.sort_index().equals(table.joint.sort_index()):
        raise ValueError("review queue does not match joint labels")
    remaining = queue[queue.review_group.ne(largest)].sort_values("order").copy()
    remaining = remaining.rename(columns={"order": "original_order"})
    remaining.insert(0, "review_order", range(1, len(remaining) + 1))
    return remaining.reset_index().set_index("review_order")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report", choices=("coverage", "members", "named", "capacity", "outside"), default="coverage")
    args = parser.parse_args()
    graph = frozen_graph(args.root)
    groups = dimensions(graph)
    table = primary_table(graph, groups)
    if args.report == "coverage":
        pd.DataFrame(coverage(table)).to_csv(sys.stdout, index=False)
    elif args.report == "capacity":
        manifest = PilotManifest.model_validate_json(Path(__file__).with_name("pilot_manifest_v1.json").read_bytes())
        pd.DataFrame(feasibility(table, manifest.target_system_count)).to_csv(sys.stdout, index=False)
    elif args.report == "outside":
        outside_review(table).to_csv(sys.stdout)
    elif args.report == "named":
        relative_overlap(table, table.index[table.source.eq("plinder")]).to_csv(sys.stdout)
    else:
        table.to_csv(sys.stdout)


if __name__ == "__main__":
    main()
