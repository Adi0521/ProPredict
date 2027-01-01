"""Explain the frozen four-roster review graph, without altering eligibility or splits."""

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from dataclasses import field as data_field
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from benchmarks.ligand_link_audit import load_nodes, load_scores
from benchmarks.ligand_pair_ledger import pair_ledger
from benchmarks.ligand_reconciliation import review_sets
from benchmarks.ligand_series import ROOT, _read, validate
from benchmarks.plinder_overlap import CLUSTERS
from benchmarks.review_bridges import BASELINE, read_rows
from benchmarks.screen_cache import file_digest, fingerprint
from benchmarks.screen_policy import load_policy
from benchmarks.screen_queue import direct_labels, grouping_inputs, merge_history


@dataclass
class ReviewGraph:
    rows: dict
    direct: set
    primary: set
    reviewed: list
    expansion: list
    system_ids: dict = data_field(default_factory=dict)

    @property
    def links(self):
        return self.reviewed + self.expansion


def incidence(rows, fields, links):
    """Represent each label by a separate vertex instead of materializing cliques."""
    names = sorted(rows)
    index = {k: i for i, k in enumerate(names)}
    labels = {}
    left, right = [], []
    for k in names:
        for field in fields:
            label = rows[k].get(field, "")
            if label.strip():
                left.append(index[k])
                right.append(labels.setdefault((field, label), len(index) + len(labels)))
    for a, b in links:
        if a not in index or b not in index:
            raise ValueError("unknown link endpoint")
        left.append(index[a])
        right.append(index[b])
    n = len(names) + len(labels)
    adj = coo_matrix(([True] * len(left), (left, right)), shape=(n, n))
    return index, labels, adj


def partition(rows, fields, links):
    index, _, adj = incidence(rows, fields, links)
    _, components = connected_components(adj, directed=False)
    first = {}
    return {k: first.setdefault(components[i], k) for k, i in index.items()}


def pair_counts(rows, fields, links, focus):
    groups = partition(rows, fields, links)
    explicit = {tuple(sorted(pair)) for pair in links}
    counts = dict(pairs=0, shared_label=0, explicit_only=0, indirect=0, disconnected=0)
    for a, b in combinations(sorted(focus), 2):
        counts["pairs"] += 1
        if groups[a] != groups[b]:
            counts["disconnected"] += 1
        elif any(rows[a].get(f, "").strip() and rows[a][f] == rows[b].get(f) for f in fields):
            counts["shared_label"] += 1
        elif (a, b) in explicit:
            counts["explicit_only"] += 1
        else:
            counts["indirect"] += 1
    return counts


def frozen_graph(root):
    sources, results = root / "sources", root / "unified/results"
    pinned = json.loads((ROOT / "pocket-unified-grouping.json").read_text())
    inputs = grouping_inputs(sources)
    if any(inputs[k] != pinned[k] for k in ("history", "release")) or load_policy().digest != pinned["policy"]:
        raise ValueError("different grouping inputs")
    provenance = json.loads((ROOT / "pocket-unified-provenance.json").read_text())
    if file_digest(sources / "annotation_table.parquet") != provenance["inputs"]["sources/annotation_table.parquet"]:
        raise ValueError("different annotation table")
    evidence = pd.read_csv(results / "evidence.csv", dtype=str, keep_default_na=False)
    if fingerprint(evidence.evidence_key.tolist()) != pinned["evidence_set"]:
        raise ValueError("different evidence keys")
    old = read_rows(ROOT / "pocket-overlap-labels.csv")
    prior = read_rows(ROOT / "foldbench-labels.csv") | read_rows(ROOT / "astex-labels.csv")
    current = direct_labels(evidence, sources)
    aliases, added = merge_history(current, old | prior)
    rows = old | prior | added
    ledger = _read(ROOT / "pocket-ligand-pairs.csv")
    decisions = _read(ROOT / "pocket-ligand-evidence.csv")
    validate(old, ledger, decisions)
    retained = review_sets(
        decisions, *[_read(ROOT / f"pocket-ligand-{n}.csv") for n in ("blind-cases", "second-calls", "reconciliation")]
    )["retain_if_either_review_flags"]
    reviewed = [(r["row_a"], r["row_b"]) for r in ledger if r["pair_id"] in retained]
    nodes, size = load_nodes(sources, rows)
    pairs = pair_ledger(rows, nodes, load_scores(sources / "retained.parquet", size))
    expansion = [(r["row_a"], r["row_b"]) for r in pairs if r["row_a"] not in old or r["row_b"] not in old]
    labels = partition(rows, BASELINE, reviewed + expansion)
    if len(set(aliases.values())) != len(current):
        raise ValueError("duplicate direct alias")
    expected = pd.read_csv(results / "groups.csv").set_index("system_id", verify_integrity=True).review_group.to_dict()
    if {k: labels[alias] for k, alias in aliases.items()} != expected:
        raise ValueError("different direct partition")
    primary = {k for k, r in current.items() if r["tier"] == "primary_review"}
    queue = pd.read_csv(ROOT / "pocket-unified-queue.csv").set_index("system_id", verify_integrity=True)
    if {k: expected[k] for k in primary} != queue.review_group.to_dict():
        raise ValueError("different primary queue")
    return ReviewGraph(
        rows,
        set(aliases.values()),
        {aliases[k] for k in primary},
        reviewed,
        expansion,
        {v: k for k, v in aliases.items()},
    )


def largest(graph):
    labels = partition(graph.rows, BASELINE, graph.links)
    counts = Counter(labels[k] for k in graph.primary)
    key = min(counts, key=lambda k: (-counts[k], k))
    return {k for k in graph.primary if labels[k] == key}


def direct_report(graph):
    for name, focus in (("all_primary", graph.primary), ("largest", largest(graph))):
        yield dict(
            scope=name,
            graph_rows=len(graph.rows),
            direct_rows=len(graph.direct),
            reviewed_links=len(graph.reviewed),
            expansion_links=len(graph.expansion),
            members=len(focus),
            **pair_counts(graph.rows, BASELINE, graph.links, focus),
        )


def summarize(labels, primary, focus):
    counts = Counter(labels[k] for k in primary)
    parts = Counter(labels[k] for k in focus)
    return dict(
        primary_groups=len(counts),
        largest_primary=max(counts.values()),
        original_parts=len(parts),
        largest_original_part=max(parts.values()),
        original_connected_pairs=sum(n * (n - 1) // 2 for n in parts.values()),
    )


def variations(graph):
    """Delete recorded edges only. Never regenerate the original cross-group ledger."""
    yield "current", BASELINE, graph.links
    for field in BASELINE:
        yield "without_" + field, tuple(f for f in BASELINE if f != field), graph.links
    yield "without_reviewed_pairs", BASELINE, graph.expansion
    yield "without_expansion_pairs", BASELINE, graph.reviewed
    yield "without_all_pairs", BASELINE, []
    yield "without_protein_representatives", ("entry", "ccd", "pocket_50", "ligand_70"), graph.links
    yield "without_ligand_similarity", ("entry", "ccd", "sequence", "structure", "pocket_50"), []
    yield "without_ligand_links", ("entry", "sequence", "structure", "pocket_50"), []
    yield "without_pocket_and_ligand_similarity", ("entry", "ccd", "sequence", "structure"), []
    yield "entry_and_protein", ("entry", "sequence", "structure"), []
    yield "entry_and_ligand", ("entry", "ccd", "ligand_70"), graph.links
    yield "entry_only", ("entry",), []
    for field in BASELINE[1:]:
        yield field + "_only", (field,), []


def ablations(graph):
    focus = largest(graph)
    for name, ids in (("full", graph.rows.keys()), ("direct", graph.direct), ("primary", graph.primary)):
        rows = {k: graph.rows[k] for k in ids}
        for variant, fields, links in variations(graph):
            retained = [(a, b) for a, b in links if a in rows and b in rows]
            labels = partition(rows, fields, retained)
            yield dict(
                scope=name,
                variant=variant,
                records=len(rows),
                explicit_edges=len(retained),
                **summarize(labels, graph.primary, focus),
            )


def label_effects(graph):
    """Remove one repeated label at a time, with all other graph edges fixed."""
    focus = largest(graph)
    index, labels, adj = incidence(graph.rows, BASELINE, graph.links)
    _, current = connected_components(adj, directed=False)
    component = current[index[min(focus)]]
    ids = [index[k] for k in sorted(focus)]
    degree = Counter(adj.col)
    touched = Counter(adj.tocsr()[ids].indices)
    for (field, label), node in sorted(labels.items()):
        if degree[node] < 2 or current[node] != component:
            continue
        # Label vertices only occur as column endpoints in the incidence matrix.
        keep = adj.col != node
        reduced = coo_matrix((adj.data[keep], (adj.row[keep], adj.col[keep])), shape=adj.shape)
        _, groups = connected_components(reduced, directed=False)
        counts = Counter(groups[ids])
        yield dict(
            field=field,
            label=label,
            records=degree[node],
            primary_members=touched[node],
            original_parts=len(counts),
            largest_original_part=max(counts.values()),
            pairs_separated=len(ids) * (len(ids) - 1) // 2 - sum(n * (n - 1) // 2 for n in counts.values()),
        )


def add_release_labels(rows, sources):
    release = pd.read_parquet(sources / "ligand_clusters.parquet", columns=["ligand_id", *CLUSTERS]).rename(
        columns=CLUSTERS
    )
    wanted = {r["ligand_id"] for r in rows.values()} - {""}
    table = release[release.ligand_id.isin(wanted)].set_index("ligand_id", verify_integrity=True)
    if set(table.index) != wanted or table.isna().any().any() or table.eq("").any().any():
        raise ValueError("missing release labels")
    lookup = table.to_dict("index")
    for row in rows.values():
        if row["ligand_id"]:
            extras = lookup[row["ligand_id"]]
            if any(row[k] != extras[k] for k in ("pocket_50", "ligand_70")):
                raise ValueError("release baseline changed")
            row.update(extras)


def cutoff_report(graph):
    """Vary release columns, keeping the same explicit edge endpoints for the controlled comparison."""
    focus = largest(graph)
    shared = [
        (a, b)
        for a, b in combinations(sorted(graph.primary), 2)
        if any(graph.rows[a].get(k, "").strip() and graph.rows[a][k] == graph.rows[b].get(k) for k in BASELINE)
    ]
    for pocket in (50, 70, 90):
        for ligand in (50, 70, 90):
            fields = ("entry", "ccd", "sequence", "structure", f"pocket_{pocket}", f"ligand_{ligand}")
            for kind, links in (("release", []), ("fixed_pairs", graph.links)):
                groups = partition(graph.rows, fields, links)
                yield dict(
                    pocket=pocket,
                    ligand=ligand,
                    policy=kind,
                    separated_shared_label_pairs=sum(groups[a] != groups[b] for a, b in shared),
                    separated_explicit_edges=sum(groups[a] != groups[b] for a, b in graph.links),
                    **summarize(groups, graph.primary, focus),
                )


def boundary_pairs(graph):
    """List only primary pairs separated by raising pocket 50 to 70 with all recorded edges fixed."""
    current = partition(graph.rows, BASELINE, graph.links)
    variant = partition(graph.rows, tuple("pocket_70" if f == "pocket_50" else f for f in BASELINE), graph.links)
    for a, b in combinations(sorted(graph.primary, key=graph.system_ids.__getitem__), 2):
        left, right = graph.rows[a], graph.rows[b]
        if left["pocket_50"].strip() and left["pocket_50"] == right["pocket_50"] and variant[a] != variant[b]:
            yield dict(
                pocket_50=left["pocket_50"],
                current_group=current[a],
                system_a=graph.system_ids[a],
                system_b=graph.system_ids[b],
                pocket_70_a=left["pocket_70"],
                pocket_70_b=right["pocket_70"],
                alternative_group_a=variant[a],
                alternative_group_b=variant[b],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    reports = {
        "pairs": direct_report,
        "ablations": ablations,
        "labels": label_effects,
        "cutoffs": cutoff_report,
        "boundary": boundary_pairs,
    }
    parser.add_argument("--report", choices=reports, default="pairs")
    args = parser.parse_args()
    graph = frozen_graph(args.root)
    if args.report in {"cutoffs", "boundary"}:
        add_release_labels(graph.rows, args.root / "sources")
    pd.DataFrame(reports[args.report](graph)).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
