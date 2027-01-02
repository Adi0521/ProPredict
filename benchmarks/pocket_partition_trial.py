"""Counterfactual split capacity on unadjudicated rows. Never emits a pilot manifest."""

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, triu

from benchmarks.ligand_link_audit import load_nodes, load_scores
from benchmarks.pocket_group_audit import partition
from benchmarks.pocket_sparsity import load
from benchmarks.screen_cache import fingerprint

TARGETS = {"pilot": 20, "development": 60, "calibration": 60, "evaluation": 120}
CAPS = (10, 20, 30, 40, 50, 100)
SIMPLE = ("standard", "tag_only")
PROTECTED = ("protein", "pocket", "receptor", "ligand")


def trial_pool(graph, table):
    table = table[table.source_tier.eq("primary_review")].copy()
    # Broader sensitivity condition keeps all frozen links in addition to ligand 50.
    broad = partition(graph.rows, ("entry", "ccd", "ligand_70", "ligand_50"), graph.links)
    ids = {v: k for k, v in graph.system_ids.items()}
    table["ligand_50"] = [graph.rows[ids[k]]["ligand_50"] for k in table.index]
    table["broad"] = [broad[ids[k]] for k in table.index]
    return table.sort_index()


def audit(table, assignment, targets):
    """Check actual selected IDs independently of the optimization variables."""
    if not table.index.is_unique or set(assignment) - set(table.index):
        raise ValueError("unknown or duplicate system")
    if not targets or any(q <= 0 for q in targets.values()) or Counter(assignment.values()) != targets:
        raise ValueError("split counts differ from targets")
    selected = table.loc[sorted(assignment)].copy()
    selected["split"] = selected.index.map(assignment)

    def crossings(field):
        if selected[field].isna().any() or selected[field].str.strip().eq("").any():
            raise ValueError(f"missing {field} label")
        return int(selected.groupby(field).split.nunique().gt(1).sum())

    for field in PROTECTED:
        if crossings(field):
            raise ValueError(f"shared {field} across splits")
    return dict(current_conflicts=crossings("joint"), ligand_50_conflicts=crossings("ligand_50"))


def limit(split, size, cap):
    return 1 if split == "pilot" else size * cap // 100


def solve(
    table,
    ligand,
    cap,
    targets=TARGETS,
    *,
    exclusive_field="ligand_50",
    exclusive_labels=frozenset(),
    minimize_share=False,
    required_ids=frozenset(),
):
    """Maximize simpler pilot slots, optionally requiring specific rows or prioritizing concentration."""
    if not table.index.is_unique or not 0 < cap <= 100:
        raise ValueError("invalid roster or percentage cap")
    if not set(required_ids).issubset(table.index):
        raise ValueError("unknown required system")
    fields = ["receptor", ligand, "priority"]
    if exclusive_labels:
        if exclusive_field not in table or not set(exclusive_labels).issubset(table[exclusive_field]):
            raise ValueError("unknown protected component")
        fields.append(exclusive_field)
    if table[fields].isna().any().any() or table[fields].eq("").any().any():
        raise ValueError("incomplete trial roster")
    if minimize_share and not exclusive_labels:
        raise ValueError("need protected groups for concentration objective")
    scale = math.lcm(*(q for split, q in targets.items() if split != "pilot"))
    buckets = table.sort_index().groupby(fields, sort=True).groups
    members = list(buckets.values())
    sizes = np.array([len(rows) for rows in members])
    endpoints = defaultdict(list)
    for i, key in enumerate(buckets):
        for side in (0, 1):
            endpoints[side, key[side]].append(i)
        if exclusive_labels and key[3] in exclusive_labels:
            endpoints[2, key[3]].append(i)
    # Integer counts per bucket and binary occupancy per endpoint and partition.
    # An endpoint can be used in at most one partition, so a bucket cannot be reused.
    n = len(targets)
    offset = len(buckets) * n
    length = offset + len(endpoints) * n
    x = np.arange(offset).reshape(-1, n)
    y = np.arange(offset, length).reshape(-1, n)
    rows, cols, data, lo, hi = [], [], [], [], []

    def add(terms, low, high):
        for c, v in terms:
            rows.append(len(lo))
            cols.append(c)
            data.append(v)
        lo.append(low)
        hi.append(high)

    for j, q in enumerate(targets.values()):
        add([(k, 1) for k in x[:, j]], q, q)
    if required_ids:
        # All rows in a bucket share the same constraints. Take mandatory IDs first.
        for i, ids in enumerate(members):
            keep = ids.isin(required_ids)
            if keep.any():
                members[i] = ids[keep].append(ids[~keep])
                add([(k, 1) for k in x[i]], keep.sum(), sizes[i])
    for i, ((side, _), ids) in enumerate(endpoints.items()):
        add([(k, 1) for k in y[i]], 0, 1)
        for j, (split, q) in enumerate(targets.items()):
            # Optional release labels restrict pool ownership, not the concentration denominator.
            bound = min(q if side == 2 else limit(split, q, cap), sizes[ids].sum())
            add([(x[k, j], 1) for k in ids] + [(y[i, j], -bound)], -np.inf, 0)
            if minimize_share and side == 2 and split != "pilot":
                # One integer unit represents 1/scale of a pool, exactly for every later target.
                add([(x[k, j], scale // q) for k in ids] + [(length, -1)], -np.inf, 0)
    length += int(minimize_share)
    matrix = coo_matrix((data, (rows, cols)), shape=(len(lo), length)).tocsr()
    cost = np.zeros(length)
    for i, key in enumerate(buckets):
        if key[2] not in SIMPLE:
            cost[x[i, list(targets).index("pilot")]] = 1
    upper = np.r_[np.repeat(sizes, n), np.ones(length - offset)]
    if minimize_share:
        # A one-unit concentration improvement outweighs all possible pilot gains.
        cost[-1] = targets["pilot"] + 1
        upper[-1] = scale
    result = milp(
        cost,
        integrality=np.ones(length),
        bounds=Bounds(0, upper),
        constraints=LinearConstraint(matrix, lo, hi),
        options={"mip_rel_gap": 0.0},
    )
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    assignment = {}
    for i, ids in enumerate(members):
        for split, count in zip(targets, np.rint(result.x[x[i]]).astype(int), strict=True):
            for key in ids[:count]:
                if key in assignment:
                    raise ValueError("reused system")
                assignment[key] = split
    if set(required_ids) - assignment.keys():
        raise ValueError("required system missing from allocation")
    return assignment


def evaluate(table, assignment, ligand, cap, targets=TARGETS):
    checks = audit(table, assignment, targets)
    if ligand == "broad" and checks["ligand_50_conflicts"]:
        raise ValueError("shared broad label")
    selected = table.loc[sorted(assignment)].copy()
    selected["split"] = selected.index.map(assignment)
    for field in ("receptor", ligand):
        if selected.groupby(field).split.nunique().gt(1).any():
            raise ValueError("shared endpoint")
    for split, subset in selected.groupby("split"):
        if any(subset[f].value_counts().max() > limit(split, len(subset), cap) for f in ("receptor", ligand)):
            raise ValueError("endpoint limit exceeded")
    # A skipped row touches two different assigned pools through its endpoints.
    owners = [table[f].map(selected.groupby(f).split.first()) for f in ("receptor", ligand)]
    bridges = owners[0].notna() & owners[1].notna() & owners[0].ne(owners[1])
    pilot = selected[selected.split.eq("pilot")]
    later = selected[selected.split.ne("pilot")]
    return dict(
        **checks,
        selected=len(selected),
        unselected=len(table) - len(selected),
        excluded_bridges=int(bridges.sum()),
        pilot_standard_or_tag=int(pilot.priority.isin(SIMPLE).sum()),
        selected_construct=int(selected.priority.eq("construct").sum()),
        selected_component=int(selected.priority.eq("component").sum()),
        largest_share_pct=round(
            100
            * max(
                g[f].value_counts(normalize=True).max() for _, g in later.groupby("split") for f in ("receptor", ligand)
            ),
            2,
        ),
        assignment_sha256=fingerprint(assignment),
    )


def observed_links(graph, nodes, scores):
    """Keep every recorded >=50 edge between reviewed rows, including non-primary bridges."""
    if graph.primary - nodes.keys():
        raise ValueError("unmapped primary ligand")
    labels = {}
    for key, node in nodes.items():
        label = graph.rows[key]["ligand_70"]
        if labels.setdefault(node, label) != label:
            raise ValueError("one ligand node has inconsistent release labels")
    keys = sorted(nodes)
    ids = np.array([nodes[k] for k in keys], dtype=int)
    local = triu(scores[ids, :][:, ids], k=1, format="coo")
    links, pairs = [], []
    for i, j, score in zip(local.row, local.col, local.data, strict=True):
        if score < 50:
            continue
        a, b = keys[i], keys[j]
        links.append((a, b))
        if a in graph.primary and b in graph.primary:
            pairs.append((graph.system_ids[a], graph.system_ids[b], score))
    labels = partition(graph.rows, ("entry", "ccd", "ligand_70"), graph.links + links)
    return {graph.system_ids[k]: labels[k] for k in graph.primary}, pairs


def trials(table, pairs=None):
    """Replay the earlier examples and check all observed primary-to-primary pairs."""
    rules = ("ligand", "broad") if pairs is None else ("ligand", "observed", "broad")
    for ligand in rules:
        for cap in CAPS:
            assignment = solve(table, ligand, cap)
            result = dict(ligand_rule=ligand, cap_pct=cap, feasible=assignment is not None)
            if assignment is not None:
                result.update(evaluate(table, assignment, ligand, cap))
            if assignment is not None and pairs is not None:
                cross = [
                    w for a, b, w in pairs if a in assignment and b in assignment and assignment[a] != assignment[b]
                ]
                if any(w >= 70 for w in cross) or (ligand != "ligand" and cross):
                    raise ValueError("unexpected shared ligand score across pools")
                result.update(cross_pool_pairs_50=len(cross), highest_crossing=max(cross, default=""))
                for split in TARGETS:
                    selected = table.loc[sorted(k for k, v in assignment.items() if v == split)]
                    result[split + "_receptors"] = selected.receptor.nunique()
                    result[split + "_ligands"] = selected[ligand].nunique()
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--scores", action="store_true")
    args = parser.parse_args()
    graph, evidence = load(args.root)
    table = trial_pool(graph, evidence)
    pairs = None
    if args.scores:
        sources = args.root / "sources"
        nodes, size = load_nodes(sources, graph.rows)
        labels, pairs = observed_links(graph, nodes, load_scores(sources / "retained.parquet", size))
        table["observed"] = table.index.map(labels)
    rows = trials(table, pairs)
    pd.DataFrame(rows).convert_dtypes().to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
