"""Replay the existing grouping policies over the additional PLINDER source records."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from benchmarks.component_roles import revised_plinder_reviews
from benchmarks.foldbench_overlap import ROOT, group_totals, grouping_labels, read_rows, scope_memberships
from benchmarks.plinder_expansion import expansion_records


def labels(root):
    records = expansion_records(root)
    reviews = pd.read_csv(ROOT / "plinder-expansion-review.csv", keep_default_na=False)
    if records.system_id.tolist() != reviews.system_id.tolist():
        raise ValueError("expansion roster differs from source review")
    for left, right in (
        ("entry_pdb_id", "entry_pdb_id"),
        ("source_mmcif_major_revision", "major"),
        ("source_mmcif_minor_revision", "minor"),
    ):
        if not records[left].eq(reviews[right]).all():
            raise ValueError("expansion source version mismatch")
    rows = records.rename(columns={"entry_pdb_id": "entry", "ligand_ccd_code": "ccd", "system_id": "requested_system"})
    rows["row_id"] = rows.requested_system
    rows["tier"] = reviews.source_tier
    if not rows.system_protein_chains_asym_id.map(len).eq(1).all():
        raise ValueError("expected one protein chain per system")
    rows["chain"] = rows.system_protein_chains_asym_id.map(lambda labels: labels[0].split(".")[1])
    instance = rows.ligand_instance.astype(str) + "."
    prefix = rows.entry + "__" + rows.system_biounit_id + "__"
    rows["ligand_id"] = prefix + instance + rows.ligand_asym_id
    if not rows.system_protein_chains_asym_id.map(lambda labels: labels[0]).eq(instance + rows.chain).all():
        raise ValueError("protein copy differs from ligand copy")
    if not (prefix + instance + rows.chain + "__" + instance + rows.ligand_asym_id).eq(rows.row_id).all():
        raise ValueError("chain or ligand instance mismatch")
    return grouping_labels(rows, root / "sources")


def review_sets(checks):
    standard = checks[checks.component_route.eq("standard_review")]
    complete = standard[standard.review_notes.eq("") & standard.terminal_route.eq("complete")]
    tags = standard[standard.review_notes.eq("terminal_missing") & standard.terminal_route.eq("tag_only_review")]
    return set(complete.system_id), set(tags.system_id)


def report(root, *, group_rows=False):
    original = read_rows(ROOT / "pocket-overlap-labels.csv")
    revised = revised_plinder_reviews().set_index("system_id")
    if set(revised.index) != {k for k, row in original.items() if row["source"] == "plinder"}:
        raise ValueError("prior source membership changed")
    for key, row in revised.iterrows():
        original[key]["tier"] = row.source_tier
    prior = read_rows(ROOT / "foldbench-labels.csv") | read_rows(ROOT / "astex-labels.csv")
    added = labels(root).set_index("row_id", verify_integrity=True).to_dict("index")
    if {row["entry"] for row in (original | prior).values()} & {row["entry"] for row in added.values()}:
        raise ValueError("previously reviewed accession in expansion")
    checks = pd.read_csv(ROOT / "plinder-expansion-checks.csv", keep_default_na=False)
    if checks.system_id.duplicated().any() or set(checks.system_id) != {
        k for k, r in added.items() if r["tier"] == "primary_review"
    }:
        raise ValueError("incomplete primary follow-up")
    complete, tags = review_sets(checks)
    for scope, policy, pairs, baseline, subset, groups in scope_memberships(
        root / "sources", ROOT, original, prior, added
    ):
        before, gain, total = group_totals(baseline, subset, groups)
        prior_groups = {groups[k] for k in baseline}
        focus = (complete | tags) & subset.keys()
        combined = {groups[k] for k in focus}
        if group_rows:
            if scope == "broad" and policy == "retain_if_either_review_flags":
                for key in sorted(focus):
                    yield dict(
                        system_id=key,
                        route="complete" if key in complete else "tag_only_review",
                        provisional_group=groups[key],
                        touches_prior_records=groups[key] in prior_groups,
                    )
            continue
        yield dict(
            scope=scope,
            policy=policy,
            new_direct_record_pairs=pairs,
            prior_primary_groups_after_links=before,
            new_primary_groups=gain,
            total_primary_groups=total,
            complete_groups=len({groups[k] for k in complete & subset.keys()}),
            complete_and_tag_groups=len(combined),
            complete_and_tag_groups_outside_prior_rows=len(combined - prior_groups),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--labels", action="store_true")
    mode.add_argument("--groups", action="store_true", help="Group membership for complete and tag-only follow-up")
    args = parser.parse_args()
    output = labels(args.root) if args.labels else pd.DataFrame(report(args.root, group_rows=args.groups))
    output.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
