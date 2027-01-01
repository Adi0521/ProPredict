"""Trace ligand 50 components in the frozen observed-link 20% trial for issue 13."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse.csgraph import breadth_first_order, connected_components

from benchmarks.ligand_link_audit import SCORES, _check_partition, load_nodes, load_scores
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


def direct_scores(path, selected, size):
    """Read only recorded scores for the selected nodes, including those below 50."""
    wanted = np.zeros(size, dtype=bool)
    wanted[list(selected)] = True
    result = {}
    for batch in pq.ParquetFile(path).iter_batches(262144, columns=SCORES):
        a, b, s = (col.to_numpy() for col in batch.columns)
        keep = wanted[a] & wanted[b] & (a != b)
        for i, j, value in zip(a[keep], b[keep], s[keep], strict=True):
            if (i, j) in result or not 0 <= value <= 100:
                raise ValueError("invalid direct score")
            result[i, j] = float(value)
    if any(result.get((j, i)) != value for (i, j), value in result.items()):
        raise ValueError("asymmetric direct score")
    return result


def path_records(table, assignment, scores, reviewed, raw):
    """Trace one shortest >=50 path per cross-pool score-node pair."""
    selected = table.loc[sorted(assignment)].copy()
    selected["split"] = selected.index.map(assignment)
    selected["records"] = selected.groupby("node").node.transform("size")
    selected["codes"] = selected.groupby("node").ligand_ccd_code.transform(lambda s: "|".join(sorted(set(s))))
    selected = selected.drop_duplicates("node").sort_values("node")
    levels = {cut: connected_components(scores >= cut, directed=False)[1] for cut in (55, 60, 65, 70)}
    scores.sort_indices()
    for cluster, subset in selected.groupby("ligand_50"):
        if subset.split.nunique() < 2:
            continue
        nodes = list(subset.itertuples())
        for pos, left in enumerate(nodes):
            candidates = [right for right in nodes[pos + 1 :] if left.split != right.split]
            if not candidates:
                continue
            a = left.node
            _, parents = breadth_first_order(scores, a, directed=True)
            for right in candidates:
                b = right.node
                route = [b]
                while route[-1] != a:
                    parent = int(parents[route[-1]])
                    if parent < 0:
                        raise ValueError("disconnected release label")
                    route.append(parent)
                route.reverse()
                outside = [n for n in route if n not in reviewed]
                if not outside or len(route) < 3 or raw.get((a, b), 0) >= 50:
                    raise ValueError("unexpected reviewed connection between pools")
                yield dict(
                    cluster=cluster,
                    pool_a=left.split,
                    pool_b=right.split,
                    ccd_a=left.codes,
                    ccd_b=right.codes,
                    row_pairs=left.records * right.records,
                    direct_score=raw.get((a, b)),
                    steps=len(route) - 1,
                    node_path="|".join(map(str, route)),
                    outside_nodes="|".join(map(str, outside)),
                    edge_scores="|".join(f"{scores[i, j]:.4f}" for i, j in zip(route[:-1], route[1:], strict=True)),
                    **{f"connected_{cut}": labels[a] == labels[b] for cut, labels in levels.items()},
                )


def path_report(root, summary, table, assignment, scores, reviewed):
    nodes = set(table.loc[sorted(assignment), "node"])
    raw = direct_scores(root / "sources" / "retained.parquet", nodes, scores.shape[0])
    paths = pd.DataFrame(path_records(table, assignment, scores, reviewed, raw))
    if paths.groupby("cluster").row_pairs.sum().to_dict() != summary.set_index("cluster").cross_pairs.to_dict():
        raise ValueError("cross-pool count mismatch")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--paths", action="store_true")
    args = parser.parse_args()
    data = replay(args.root)
    report = path_report(args.root, *data) if args.paths else data[0]
    report.to_csv(sys.stdout, index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
