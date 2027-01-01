"""Counterfactual split capacity on unadjudicated rows. Never emits a pilot manifest."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from benchmarks.pocket_group_audit import partition
from benchmarks.pocket_sparsity import load
from benchmarks.screen_cache import fingerprint

TARGETS = {"pilot": 20, "development": 60, "calibration": 60, "evaluation": 120}
CAPS = (10, 20, 30, 40, 50, 100)
SIMPLE = ("standard", "tag_only")
PROTECTED = ("protein", "pocket", "receptor", "ligand")


def trial_pool(root):
    graph, table = load(root)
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


def solve(table, ligand, cap, targets=TARGETS):
    """Maximize standard or tag-only pilot slots. Other pools are feasibility counts."""
    if not table.index.is_unique or not 0 < cap <= 100:
        raise ValueError("invalid roster or percentage cap")
    fields = ["receptor", ligand, "priority"]
    if table[fields].isna().any().any() or table[fields].eq("").any().any():
        raise ValueError("incomplete trial roster")
    buckets = table.sort_index().groupby(fields, sort=True).groups
    members = list(buckets.values())
    sizes = np.array([len(rows) for rows in members])
    endpoints = defaultdict(list)
    for i, key in enumerate(buckets):
        for side in (0, 1):
            endpoints[side, key[side]].append(i)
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
    for i, ids in enumerate(endpoints.values()):
        add([(k, 1) for k in y[i]], 0, 1)
        for j, (split, q) in enumerate(targets.items()):
            bound = min(limit(split, q, cap), sizes[ids].sum())
            add([(x[k, j], 1) for k in ids] + [(y[i, j], -bound)], -np.inf, 0)
    matrix = coo_matrix((data, (rows, cols)), shape=(len(lo), length)).tocsr()
    cost = np.zeros(length)
    for i, key in enumerate(buckets):
        if key[2] not in SIMPLE:
            cost[x[i, list(targets).index("pilot")]] = 1
    upper = np.r_[np.repeat(sizes, n), np.ones(length - offset)]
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


def trials(table):
    for ligand in ("ligand", "broad"):
        for cap in CAPS:
            assignment = solve(table, ligand, cap)
            result = dict(ligand_rule=ligand, cap_pct=cap, feasible=assignment is not None)
            if assignment is not None:
                result.update(evaluate(table, assignment, ligand, cap))
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    pd.DataFrame(trials(trial_pool(args.root))).convert_dtypes().to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
