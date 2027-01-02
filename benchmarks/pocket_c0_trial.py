"""Replay the c0 relationship review without modifying split or enrollment rules."""

from itertools import combinations

import pandas as pd
from scipy.sparse.csgraph import connected_components

from benchmarks.pocket_group_audit import partition
from benchmarks.pocket_partition_trial import TARGETS, evaluate, solve


def focus_pairs(table, scores):
    """Reapply the two-step or connected-at-65 test across all primary c0 nodes."""
    labels = table.loc[table.ligand_50.eq("c0"), ["node", "observed"]].drop_duplicates().set_index("node")
    if not labels.index.is_unique:
        raise ValueError("one node has multiple observed groups")
    nodes = sorted(labels.index)
    observed = labels.observed.to_dict()
    neighbors = scores[nodes, :] >= 50
    near = (neighbors @ neighbors.T).toarray()
    _, strong = connected_components(scores >= 65, directed=False)
    return {
        (nodes[i], nodes[j])
        for i, j in combinations(range(len(nodes)), 2)
        if observed[nodes[i]] != observed[nodes[j]] and (near[i, j] or strong[nodes[i]] == strong[nodes[j]])
    }


def protect(table, edges):
    """Constrain every instance at either score node. Keep other release groups intact."""
    ids = set(table.loc[table.ligand_50.eq("c0"), "node"])
    components = partition({k: {} for k in ids}, (), sorted(edges))
    return pd.Series(
        [f"node_{components[r.node]}" if r.ligand_50 == "c0" else r.ligand_50 for r in table.itertuples()],
        index=table.index,
    )


def count_pairs(table, assignment, edges):
    rows = table.loc[sorted(assignment), ["node", "ligand_50"]].copy()
    rows["pool"] = rows.index.map(assignment)
    if rows.groupby("node").pool.nunique().gt(1).any():
        raise ValueError("one ligand node in different pools")
    owners = rows.groupby("node").pool.first().to_dict()
    present = {(a, b) for a, b in edges if a in owners and b in owners}
    crossed = {(a, b) for a, b in present if owners[a] != owners[b]}
    return present, crossed


def trials(data, pairs, calls):
    _, table, original, scores, _ = data
    nodes = pairs[["pair_id", "node_a", "node_b"]].drop_duplicates()
    reviewed = nodes.merge(calls, on="pair_id", validate="1:1")
    if len(nodes) != len(calls) or len(reviewed) != len(nodes):
        raise ValueError("incomplete review")
    core = {(r.node_a, r.node_b) for r in reviewed.itertuples() if r.evidence == "core"}
    feature = {(r.node_a, r.node_b) for r in reviewed.itertuples() if r.evidence == "feature"}
    focus = {(r.node_a, r.node_b) for r in reviewed.itertuples()}
    universe = focus_pairs(table, scores)
    if count_pairs(table, original, universe)[1] != focus:
        raise ValueError("original focus does not reproduce")
    for name, edges in (
        ("original", set()),
        ("other_clusters", set()),
        ("core", core),
        ("core_and_feature", core | feature),
        ("all_reviewed", focus),
        ("full_focus_rule", universe),
        ("core_retain", core),
        ("core_and_feature_retain", core | feature),
        ("all_reviewed_retain", focus),
        ("full_focus_rule_retain", universe),
    ):
        required = set()
        if name.endswith("_retain"):
            for r in pairs.itertuples():
                if (r.node_a, r.node_b) in edges:
                    required.update((r.system_a, r.system_b))
        if name == "original":
            chosen = original
        else:
            # Keep the original bucket order for the published all-except-c0 control.
            labels = protect(table, edges) if edges else table.ligand_50
            restricted = table.assign(protected=labels)
            sizes = restricted.protected.value_counts()
            protected = set(sizes[sizes.gt(1)].index) - {"c0"}
            chosen = solve(
                restricted,
                "observed",
                20,
                exclusive_field="protected",
                exclusive_labels=protected,
                required_ids=required,
            )
        row = dict(
            scenario=name, protected_pairs=len(edges), required_records=len(required), feasible=chosen is not None
        )
        if chosen is None:
            yield row
            continue
        checks = evaluate(table, chosen, "observed", 20)
        if name != "original":
            pools = restricted.assign(pool=table.index.map(chosen))
            if pools[pools.protected.isin(protected)].groupby("protected").pool.nunique().gt(1).any():
                raise ValueError("protected group crosses pools")
        present, crossed = count_pairs(table, chosen, universe)
        if crossed & edges:
            raise ValueError("protected pair crosses pools")
        selected = table.loc[sorted(chosen)].copy()
        selected["pool"] = selected.index.map(chosen)
        counts = selected[selected.ligand_50.eq("c0")].pool.value_counts()
        row.update(
            pilot_standard_or_tag=checks["pilot_standard_or_tag"],
            reviewed_both_present=len(focus & present),
            reviewed_crossings=len(focus & crossed),
            core_both_present=len(core & present),
            core_crossings=len(core & crossed),
            feature_crossings=len(feature & crossed),
            new_crossings=len(crossed - focus),
            total_focus_crossings=len(crossed),
            all_release_conflicts=checks["ligand_50_conflicts"],
            max_later_c0_pct=round(100 * max(counts.get(k, 0) / n for k, n in TARGETS.items() if k != "pilot"), 2),
            joint_conflicts=checks["current_conflicts"],
            assignment_sha256=checks["assignment_sha256"],
        )
        yield row
