"""Triage the direct evidence on a fixed graph including historical bridge records."""

from importlib.metadata import version
from pathlib import Path

import pandas as pd

from benchmarks.foldbench_overlap import ROOT, grouping_labels, read_rows, scope_memberships
from benchmarks.review_groups import connected_groups
from benchmarks.screen_cache import file_digest


def direct_labels(evidence, sources):
    rows = evidence.rename(
        columns={"system_id": "row_id", "entry_pdb_id": "entry", "ligand_ccd_code": "ccd", "source_tier": "tier"}
    ).copy()
    rows["requested_system"] = rows.row_id
    rows["chain"] = rows.system_protein_chains_asym_id.str.split(".").str[-1]
    rows["ligand_id"] = (
        rows.entry + "__" + rows.system_biounit_id + "__" + rows.ligand_instance.astype(str) + "." + rows.ligand_asym_id
    )
    return grouping_labels(rows, sources).set_index("row_id", verify_integrity=True).to_dict("index")


def merge_history(current, historical):
    """Avoid applying the rules for new links to already reviewed aliases."""
    by_ligand = {r["ligand_id"]: k for k, r in historical.items() if r["ligand_id"]}
    if len(by_ligand) != sum(bool(r["ligand_id"]) for r in historical.values()):
        raise ValueError("ambiguous historical ligand identity")
    aliases, added = {}, {}
    for key, row in current.items():
        previous = by_ligand.get(row["ligand_id"])
        if key in historical and previous != key:
            raise ValueError("changed ligand identity")
        if previous:
            if any(
                row[k] != historical[previous][k]
                for k in ("entry", "chain", "ccd", "sequence", "structure", "pocket_50", "ligand_50", "ligand_70")
            ):
                raise ValueError(f"historical label mismatch for {key}")
            aliases[key] = previous
        else:
            aliases[key] = key
            added[key] = row
    return aliases, added


def groups(evidence, sources, policy):
    old = read_rows(ROOT / "pocket-overlap-labels.csv")
    prior = read_rows(ROOT / "foldbench-labels.csv") | read_rows(ROOT / "astex-labels.csv")
    current = direct_labels(evidence, sources)
    aliases, added = merge_history(current, old | prior)
    if policy.group_fields[-1] == "ligand_50":
        labels = connected_groups(old | prior | added, policy.group_fields)
    else:
        ((_, _, _, _, _, labels),) = scope_memberships(
            sources, ROOT, old, prior, added, broad_policy="retain_if_either_review_flags"
        )
    return {k: labels[alias] for k, alias in aliases.items()}


def grouping_inputs(sources):
    release = ["sequence", "structure", "ligand_clusters", "retained"]
    history = [
        "pocket-overlap-labels",
        "foldbench-labels",
        "astex-labels",
        *("pocket-ligand-" + name for name in ("pairs", "evidence", "blind-cases", "second-calls", "reconciliation")),
    ]
    return {
        "release": {name: file_digest(sources / (name + ".parquet")) for name in release},
        "history": {name: file_digest(ROOT / (name + ".csv")) for name in history},
        "code": {
            name: file_digest(Path(__file__).with_name(name + ".py"))
            for name in (
                "screen_queue",
                "foldbench_overlap",
                "plinder_overlap",
                "review_groups",
                "ligand_series",
                "ligand_link_audit",
                "ligand_pair_ledger",
                "ligand_reconciliation",
                "review_bridges",
                "screen_roster",
                "plinder_queue",
                "foldbench_queue",
                "pocket_screen",
            )
        },
        "scipy": version("scipy"),
    }


def review_priority(row):
    if row.terminal_route not in {"complete", "tag_only_review"}:
        return "construct"
    if row.component_route != "standard_review":
        return "component"
    if row.terminal_route == "complete" and not row.review_notes:
        return "standard"
    if row.terminal_route == "tag_only_review" and row.review_notes == "terminal_missing":
        return "tag_only"
    return "other"


QUESTIONS = {
    "standard": "Verify ligand support and reference correspondence",
    "tag_only": "Verify tag boundaries and ligand support",
    "component": "Determine component role and whether omission changes the reference",
    "construct": "Resolve missing positions or construct boundaries",
    "other": "Resolve remaining numbering or occupancy notes",
}


def prioritize(evidence, labels, policy):
    """Pick one starting case per group before repeating any group."""
    ranks = {key: i for i, key in enumerate(policy.priorities)}
    primary = evidence[evidence.source_tier.eq("primary_review")].copy()
    primary["review_group"] = primary.system_id.map(labels)
    if primary.review_group.isna().any() or primary.review_group.eq("").any():
        raise ValueError("ungrouped primary review")
    primary["priority"] = [review_priority(row) for row in primary.itertuples()]
    primary["rank"] = primary.priority.map(ranks)
    primary["first_check"] = primary.priority.map(QUESTIONS)
    primary = primary.sort_values(["rank", "system_id"])
    primary["group_order"] = primary.groupby("review_group").cumcount() + 1
    primary["group_size"] = primary.groupby("review_group").system_id.transform("size")
    primary = primary.sort_values(["group_order", "rank", "system_id"]).reset_index(drop=True)
    primary["order"] = primary.index + 1
    return primary[
        [
            "order",
            "priority",
            "source",
            "source_id",
            "system_id",
            "taxonomy",
            "review_group",
            "group_order",
            "group_size",
            "first_check",
            "terminal_route",
            "component_route",
            "review_notes",
            "companions",
            "holds",
        ]
    ]


def backlog(ledger, evidence, policy):
    """Keep identity holds and missing deposits separate from primary adjudication."""
    keys = ["source", "source_id", "system_id"]
    manual = ledger[ledger.route.eq("manual")][[*keys, "reason"]].copy()
    manual["priority"] = "manual"
    missing = evidence[evidence.blocking_reasons.isin(["missing_revision", "missing_ligand_file"])][
        [*keys, "blocking_reasons"]
    ]
    missing = missing.rename(columns={"blocking_reasons": "reason"})
    missing["priority"] = "missing_evidence"
    pending = pd.concat([manual, missing], ignore_index=True)
    pending["rank"] = pending.priority.map({key: i for i, key in enumerate(policy.priorities)})
    return pending.sort_values(["rank", "reason", "source", "source_id"]).drop(columns="rank")
