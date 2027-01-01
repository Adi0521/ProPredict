"""Trace ligand 50 components in the frozen observed-link 20% trial for issue 13."""

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.sparse.csgraph import connected_components

from benchmarks.ligand_link_audit import _check_partition, load_nodes, load_scores
from benchmarks.ligand_series import ROOT
from benchmarks.pocket_partition_trial import TARGETS, evaluate, observed_links, solve, trial_pool
from benchmarks.pocket_sparsity import load


def crossings(table, assignment):
    """Count unordered cross-pool record pairs separately from unique chemical nodes."""
    if not table.index.is_unique or set(assignment) - set(table.index) or set(assignment.values()) - set(TARGETS):
        raise ValueError("unexpected system or pool")
    if table[["ligand_50", "node"]].isna().any().any() or table.ligand_50.str.strip().eq("").any():
        raise ValueError("missing ligand label or score node")
    selected = table.loc[sorted(assignment)].copy()
    selected["split"] = selected.index.map(assignment)
    if selected.groupby("node").split.nunique().gt(1).any():
        raise ValueError("same score node in multiple pools")
    rows = []
    totals = table.ligand_50.value_counts()
    for cluster, subset in selected.groupby("ligand_50", sort=True):
        counts = subset.split.value_counts()
        if len(counts) < 2:
            continue
        rows.append(
            dict(
                cluster=cluster,
                primary=totals[cluster],
                selected=len(subset),
                unique_nodes=subset.node.nunique(),
                cross_pairs=(len(subset) ** 2 - int(counts.pow(2).sum())) // 2,
                **{pool: counts.get(pool, 0) for pool in TARGETS},
            )
        )
    return pd.DataFrame(rows, columns=["cluster", "primary", "selected", "unique_nodes", "cross_pairs", *TARGETS])


def replay(root):
    graph, evidence = load(root)
    table = trial_pool(graph, evidence)
    sources = root / "sources"
    nodes, size = load_nodes(sources, graph.rows)
    scores = load_scores(sources / "retained.parquet", size)
    _, components = connected_components(scores, directed=False)
    _check_partition(graph.rows, nodes, components, "ligand_50")
    observed, pairs = observed_links(graph, nodes, scores)
    table["node"] = table.index.map({graph.system_ids[k]: nodes[k] for k in graph.primary})
    table["observed"] = table.index.map(observed)
    assignment = solve(table, "observed", 20)
    if assignment is None:
        raise ValueError("could not replay the observed 20% trial")
    checks = evaluate(table, assignment, "observed", 20)
    reference = pd.read_csv(ROOT / "pocket-partition-scores.csv")
    (trial,) = reference[reference.ligand_rule.eq("observed") & reference.cap_pct.eq(20)].to_dict("records")
    if any(trial[k] != v for k, v in checks.items()):
        raise ValueError("trial metrics or assignment digest changed")
    if any(a in assignment and b in assignment and assignment[a] != assignment[b] for a, b, _ in pairs):
        raise ValueError("direct recorded similarity across pools at 50 or above")
    summary = crossings(table, assignment)
    if len(summary) != trial["ligand_50_conflicts"]:
        raise ValueError("unexpected number of crossings")
    sizes = pd.Series(components).value_counts()
    summary["release_nodes"] = [
        sizes[components[table.loc[table.ligand_50.eq(c), "node"].iloc[0]]] for c in summary.cluster
    ]
    summary["reviewed_nodes"] = [
        len({n for k, n in nodes.items() if graph.rows[k]["ligand_50"] == c}) for c in summary.cluster
    ]
    return summary, table, assignment, scores, set(nodes.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary, *_ = replay(args.root)
    summary.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
