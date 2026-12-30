"""Summarize observed overlap from the committed label ledger. Print CSV only."""

import csv
import sys
from collections import Counter
from itertools import product
from pathlib import Path

from benchmarks.review_groups import BASELINE, EXACT, PROTEIN, connected_groups

LABELS = Path(__file__).resolve().parents[1] / "Process" / "pocket-overlap-labels.csv"
COMPARISONS = {
    "accession_and_ccd": EXACT,
    "sequence": ("sequence",),
    "structure": ("structure",),
    "protein": PROTEIN,
    "pocket_50": ("pocket_50",),
    "ligand_50": ("ligand_50",),
    "protein_and_exact": PROTEIN + EXACT,
    "without_ligand_similarity": PROTEIN + EXACT + ("pocket_50",),
    "without_pocket_overlap": PROTEIN + EXACT + ("ligand_50",),
    **{
        f"joint_{pocket}_{ligand}": PROTEIN + EXACT + (f"pocket_{pocket}", f"ligand_{ligand}")
        for pocket, ligand in product((50, 70, 90), repeat=2)
    },
}


def compare(rows, fields):
    """Build on all records before projecting onto primary and historical subsets."""
    groups = connected_groups(rows, fields)
    primary = {key: row for key, row in rows.items() if row["tier"] == "primary_review"}
    historical = {key for key, row in rows.items() if row["source"] == "historical"}
    new = primary.keys() - historical
    counts = Counter(groups[key] for key in primary)

    def represented(keys):
        return {groups[key] for key in keys}

    return {
        "all_groups": len(set(groups.values())),
        "primary_groups": len(counts),
        "plinder_primary_groups": len(represented(new)),
        "historical_primary_groups": len(represented(primary.keys() & historical)),
        "shared_primary_groups": len(represented(new) & represented(primary.keys() & historical)),
        "plinder_primary_groups_touching_any_history": len(represented(new) & represented(historical)),
        "long_primary_groups": len(represented(key for key in primary if int(rows[key]["chain_length"]) > 263)),
        "largest_primary_group_rows": max(counts.values(), default=0),
        "singleton_primary_groups": sum(n == 1 for n in counts.values()),
        "groups_if_primary_rows_only": len(set(connected_groups(primary, fields).values())),
    }


def summary(path=LABELS):
    with path.open(newline="") as f:
        records = list(csv.DictReader(f))
    rows = {r["row_id"]: r for r in records}
    if not rows or "" in rows or len(rows) != len(records):
        raise ValueError("expected unique, nonempty review IDs")
    baseline = connected_groups(rows, BASELINE)
    if any(r["joint_50"] != baseline[key] for key, r in rows.items()):
        raise ValueError("stored component differs from recomputed group")
    for name, fields in COMPARISONS.items():
        yield {"comparison": name, **compare(rows, fields)}

    # Keep every row and exact link, masking only release proxies for changed major versions.
    for row in rows.values():
        if row["review_major"] != row["release_major"]:
            for field in set(BASELINE) - set(EXACT):
                row[field] = ""
    yield {"comparison": "joint_50_50_mask_changed_major", **compare(rows, BASELINE)}


if __name__ == "__main__":
    results = list(summary())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
