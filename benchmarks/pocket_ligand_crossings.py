"""Trace ligand 50 components in the frozen observed-link 20% trial for issue 13."""

import argparse
import sys
from itertools import combinations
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


def protection_trials(summary, table, assignment):
    """Hold the trial endpoints fixed and vary only additional exclusivity constraints."""
    clusters = sorted(summary.cluster)
    cases = [
        ("ligand_50", "|".join(combo) or "none", set(combo), False)
        for n in range(len(clusters) + 1)
        for combo in combinations(clusters, n)
    ]
    for field in ("ligand_50", "broad"):
        repeated = set(table[field].value_counts().loc[lambda counts: counts > 1].index)
        if field == "ligand_50":
            cases.append((field, "all_except_c0", repeated - {"c0"}, False))
        cases.extend((field, "all", repeated, objective) for objective in (False, True))
    for field, case, labels, balance in cases:
        chosen = solve(table, "observed", 20, exclusive_field=field, exclusive_labels=labels, minimize_share=balance)
        if case == "none" and chosen != assignment:
            raise ValueError("did not reproduce baseline")
        row = dict(
            field=field, protected=case, objective="concentration" if balance else "pilot", feasible=chosen is not None
        )
        if chosen is None:
            yield row
            continue
        checks = evaluate(table, chosen, "observed", 20)
        selected = table.loc[sorted(chosen)].copy()
        selected["split"] = selected.index.map(chosen)
        if selected[selected[field].isin(labels)].groupby(field).split.nunique().gt(1).any():
            raise ValueError("a protected group was split")
        conflicts = crossings(table, chosen)
        later = selected[selected.split.ne("pilot")]
        counts = later.groupby(["split", field]).size()
        shares = counts / counts.index.get_level_values("split").map(TARGETS).to_numpy()
        pool, largest = shares.idxmax()
        row.update(
            crossing_labels="|".join(conflicts.cluster),
            cross_pairs=int(conflicts.cross_pairs.sum()),
            merged_conflicts=int(selected.groupby("broad").split.nunique().gt(1).sum()),
            largest_later_label=largest,
            largest_pool=pool,
            largest_count=counts[pool, largest],
            largest_pct=round(shares.max() * 100, 3),
            pilot_standard_or_tag=checks["pilot_standard_or_tag"],
            joint_conflicts=checks["current_conflicts"],
            assignment_sha256=checks["assignment_sha256"],
        )
        yield row


def sensitivity(table, scores):
    """Keep all other release groups intact. Vary only full-release paths inside c0."""
    nodes = table.node.to_numpy()
    is_c0 = table.ligand_50.eq("c0")
    if not is_c0.any():
        raise ValueError("expected the pinned c0 component")
    # Neighbors include score nodes outside the review roster.
    neighbors = scores[nodes, :] >= 50
    near = (neighbors @ neighbors.T).toarray()
    for cut in (50, 55, 60, 65, 70):
        _, components = connected_components(scores >= cut, directed=False)
        labels = table.ligand_50.copy()
        labels.loc[is_c0] = ["c0." + str(i) for i in components[nodes[is_c0]]]
        restricted = table.assign(protected=labels)
        sizes = labels.value_counts()
        assignment = solve(
            restricted, "observed", 20, exclusive_field="protected", exclusive_labels=set(sizes[sizes > 1].index)
        )
        if assignment is None:
            raise ValueError("unexpected infeasible ownership trial")
        checks = evaluate(table, assignment, "observed", 20)
        pools = table.index.map(assignment).to_numpy()
        if restricted.assign(pool=pools).groupby("protected").pool.nunique().gt(1).any():
            raise ValueError("protected component split between pools")
        selected = is_c0.to_numpy() & pd.notna(pools)
        a, b = np.triu_indices(len(table), k=1)
        cross = selected[a] & selected[b] & (pools[a] != pools[b])
        if int(cross.sum()) != crossings(table, assignment).cross_pairs.sum():
            raise ValueError("unexpected crossing outside c0")
        counts = table.assign(split=pools).loc[is_c0, "split"].value_counts()
        yield dict(
            c0_cutoff=cut,
            selected_c0=int(selected.sum()),
            **{pool: int(counts.get(pool, 0)) for pool in TARGETS},
            cross_pairs=int(cross.sum()),
            two_step_pairs=int(near[a[cross], b[cross]].sum()),
            max_later_c0_pct=round(100 * max(counts.get(k, 0) / n for k, n in TARGETS.items() if k != "pilot"), 3),
            pilot_standard_or_tag=checks["pilot_standard_or_tag"],
            release_crossings=checks["ligand_50_conflicts"],
            joint_conflicts=checks["current_conflicts"],
            assignment_sha256=checks["assignment_sha256"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paths", action="store_true")
    mode.add_argument("--protect", action="store_true")
    mode.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    data = replay(args.root)
    if args.sensitivity:
        report = pd.DataFrame(sensitivity(data[1], data[3]))
    elif args.protect:
        report = pd.DataFrame(protection_trials(*data[:3]))
    else:
        report = path_report(args.root, *data) if args.paths else data[0]
    report.to_csv(sys.stdout, index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
