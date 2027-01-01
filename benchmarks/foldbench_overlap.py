"""Replay fixed overlap policies after adding FoldBench. No split assignments."""

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

from benchmarks.ligand_link_audit import load_nodes, load_scores
from benchmarks.ligand_pair_ledger import pair_ledger
from benchmarks.ligand_reconciliation import review_sets
from benchmarks.ligand_series import ROOT, _read, validate
from benchmarks.plinder_overlap import CLUSTERS, _protein_labels
from benchmarks.review_bridges import BASELINE, read_rows
from benchmarks.review_groups import BASELINE as RELEASE_50
from benchmarks.review_groups import PROTEIN, connected_groups


def labels(sources, root=ROOT):
    roster = pd.read_csv(root / "foldbench-screen.csv", keep_default_na=False, dtype=str)
    broad = roster[~roster.reason_code.isin(["outside_broad_screen", "archive_overlap"])].copy()
    broad["entry"] = broad.entry_pdb_id
    broad["ccd"] = broad.foldbench_ligand_ccd_code
    broad["chain"] = broad.native_chain_id_1
    broad["row_id"] = "fold:" + broad.pdb_id + ":" + broad.native_chain_id_1 + ":" + broad.native_chain_id_2
    # Resolve the requested interface even when a different system at this accession passed.
    broad["ligand_id"] = broad.entry + "__" + broad.pdb_assembly_id + "__" + broad.native_ligand_chain_asym_id
    data = pd.read_parquet(
        sources / "annotation_table.parquet",
        columns=["entry_pdb_id", "ligand_id", "ligand_ccd_code", "system_protein_chains_asym_id", "system_id"],
        filters=[("entry_pdb_id", "in", broad.entry.tolist())],
    )
    data = data.rename(columns={"ligand_ccd_code": "ccd", "system_id": "requested_system"})
    rows = broad.merge(data, on=["entry_pdb_id", "ligand_id", "ccd"], how="left", validate="1:1")
    for row in rows[rows.requested_system.notna()].itertuples():
        if list(row.system_protein_chains_asym_id) != [row.native_protein_chain_asym_id]:
            raise ValueError("unexpected FoldBench protein instance")
    rows.loc[rows.requested_system.isna(), "ligand_id"] = ""
    reviews = pd.read_csv(root / "foldbench-review.csv").set_index("system_id", verify_integrity=True)
    matched = rows.reason_code.eq("matched")
    if (
        set(rows.loc[matched, "system_id"]) != set(reviews.index)
        or not rows.loc[matched, "system_id"].eq(rows.loc[matched, "requested_system"]).all()
    ):
        raise ValueError("FoldBench system mismatch")
    rows["tier"] = "screened_out"
    rows.loc[matched, "tier"] = rows.loc[matched, "system_id"].map(reviews.source_tier)
    return grouping_labels(rows, sources)


def grouping_labels(rows, sources):
    """Attach fixed release labels to a single-chain source roster."""
    for name in PROTEIN:
        rows = _protein_labels(rows, pd.read_parquet(sources / f"{name}.parquet"), name)
    columns = {key: field for key, field in CLUSTERS.items() if field in {*BASELINE, *RELEASE_50}}
    clusters = pd.read_parquet(sources / "ligand_clusters.parquet", columns=["ligand_id", *columns]).rename(
        columns=columns
    )
    rows = rows.merge(clusters, on="ligand_id", how="left", validate="m:1")
    if rows.loc[rows.ligand_id.ne(""), list(columns.values())].isna().any().any():
        raise ValueError("missing release grouping labels")
    return (
        rows[["row_id", "entry", "chain", "ccd", "requested_system", "ligand_id", "tier", *PROTEIN, *columns.values()]]
        .fillna("")
        .sort_values("row_id")
    )


def linked_groups(rows, added, fields, links):
    """Allow a new record to join two existing groups even if it was screened out."""
    if rows.keys() & added.keys():
        raise ValueError("duplicate review IDs")
    combined = {k: dict(row) for k, row in (rows | added).items()}
    fields = list(fields)
    for idx, (a, b) in enumerate(links):
        field = f"edge_{idx}"
        fields.append(field)
        combined[a][field] = combined[b][field] = "linked"
    return connected_groups(combined, tuple(fields))


def group_totals(rows, added, groups):
    def primary_groups(subset):
        return {groups[k] for k, r in subset.items() if r["tier"] == "primary_review"}

    prior = primary_groups(rows)
    new = primary_groups(added)
    return len(prior), len(new - prior), len(prior | new)


def compare(rows, added, fields, links):
    return group_totals(rows, added, linked_groups(rows, added, fields, links))


def report(sources, root=ROOT):
    old = read_rows(root / "pocket-overlap-labels.csv")
    added = labels(sources, root).set_index("row_id", verify_integrity=True).to_dict("index")
    if {r["entry"] for r in old.values()} & {r["entry"] for r in added.values()}:
        raise ValueError("FoldBench accession already reviewed")
    yield from compare_scopes(sources, root, old, {}, added)


def scope_memberships(sources, root, old, prior, added, *, broad_policy=None):
    """Preserve previous expansion records and count gains from this source only."""
    if old.keys() & prior.keys() or (old.keys() | prior.keys()) & added.keys():
        raise ValueError("duplicate review IDs")
    ledger = _read(root / "pocket-ligand-pairs.csv")
    decisions = _read(root / "pocket-ligand-evidence.csv")
    validate(old, ledger, decisions)
    policies = review_sets(
        decisions,
        *[_read(root / f"pocket-ligand-{name}.csv") for name in ("blind-cases", "second-calls", "reconciliation")],
    )
    nodes, size = load_nodes(sources, old | prior | added)
    graph = load_scores(sources / "retained.parquet", size)
    prior_matched = {k: r for k, r in prior.items() if r["tier"] != "screened_out"}
    new_matched = {k: r for k, r in added.items() if r["tier"] != "screened_out"}
    scopes = [("before_matched" if prior else "original", prior_matched, {}), ("matched", prior_matched, new_matched)]
    if prior:
        scopes.append(("before_broad", prior, {}))
    scopes.append(("broad", prior, added))
    for scope, previous, subset in scopes:
        if broad_policy and scope != "broad":
            continue
        expansion = previous | subset
        queue = old | expansion
        extra = []
        if expansion:
            pairs = pair_ledger(queue, {k: v for k, v in nodes.items() if k in queue}, graph)
            extra = [(p["row_a"], p["row_b"]) for p in pairs if p["row_a"] in expansion or p["row_b"] in expansion]
        for name in ("release_70", "second", "reconciled", "retain_if_either_review_flags", "release_50"):
            if broad_policy and name != broad_policy:
                continue
            links = []
            if name in policies:
                links = [(p["row_a"], p["row_b"]) for p in ledger if p["pair_id"] in policies[name]] + extra
            baseline = old | previous
            groups = linked_groups(baseline, subset, RELEASE_50 if name == "release_50" else BASELINE, links)
            pairs_added = sum(a in subset or b in subset for a, b in extra) if name in policies else ""
            yield scope, name, pairs_added, baseline, subset, groups


def compare_scopes(sources, root, old, prior, added):
    for scope, name, pairs_added, baseline, subset, groups in scope_memberships(sources, root, old, prior, added):
        yield scope, len(subset), name, pairs_added, *group_totals(baseline, subset, groups)


def main(label_builder, report_builder, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--labels", action="store_true")
    args = parser.parse_args()
    if args.labels:
        label_builder(args.sources).to_csv(sys.stdout, index=False)
    else:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(
            [
                "scope",
                "added_rows",
                "policy",
                "new_direct_record_pairs",
                "prior_primary_groups_after_links",
                "new_primary_groups",
                "total_primary_groups",
            ]
        )
        writer.writerows(report_builder(args.sources))


if __name__ == "__main__":
    main(labels, report, __doc__)
