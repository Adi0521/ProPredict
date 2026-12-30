"""Apply the draft review policy to historical audit tables. Print CSV only."""

import csv
import sys
from pathlib import Path

AUDIT_DIR = Path(__file__).resolve().parents[1] / "Process"

_BLOCK = ("incomplete_backbone", "nonstandard_residue")
_UNCERTAIN = ("pocket_partial", "backbone_partial", "zero_occupancy", "alternate_location", "pocket_hetero")
_REVIEW = ("numbering_gap", "insertion_code", "distant_sidechain_partial", "extra_hetero", "hydrogen_only_hetero")
_COUNTS = (
    "declared_positions",
    "internal_missing",
    "terminal_missing",
    "zero_only",
    "chain_alias_atoms",
    "position_not_unique",
    "occupancy_disambiguated",
    "unverified",
    "hetero_unmatched",
    "ligand_atoms",
    "ligand_matched",
)


def _flag(value: str) -> bool:
    if value not in ("True", "False"):
        raise ValueError("Invalid audit flag")
    return value == "True"


def review(screen: dict, deposit: dict) -> dict:
    """Keep all applicable reasons. A tier alone never authorizes enrollment."""
    if screen["source_id"] != deposit["source_id"] or deposit["major"] != "1":
        raise ValueError("Expected a matching first-major-version deposit")
    if any(not deposit[key] or not deposit[key].isascii() or not deposit[key].isdigit() for key in _COUNTS):
        raise ValueError("Invalid deposit count")
    n = {key: int(deposit[key]) for key in _COUNTS}
    if n["occupancy_disambiguated"] > n["position_not_unique"] or n["ligand_matched"] > n["ligand_atoms"]:
        raise ValueError("Inconsistent match counts")
    if (
        not n["declared_positions"]
        or sum(n[k] for k in ("terminal_missing", "internal_missing", "zero_only")) > n["declared_positions"]
    ):
        raise ValueError("Inconsistent polymer counts")

    blocked = [k for k in _BLOCK if _flag(screen[k])]
    uncertain = [k for k in _UNCERTAIN if _flag(screen[k])]
    notes = [k for k in _REVIEW if _flag(screen[k])]
    blocked.extend(k for k in ("zero_only", "unverified", "hetero_unmatched") if n[k])
    if n["position_not_unique"] > n["occupancy_disambiguated"]:
        blocked.append("ambiguous_position")
    if not n["ligand_atoms"] or n["ligand_matched"] != n["ligand_atoms"]:
        blocked.append("ligand_incomplete")
    for key in ("ligand_partial", "ligand_alt"):
        if deposit[key] == "":
            blocked.append("unknown_" + key)
        elif _flag(deposit[key]):
            uncertain.append(key)
    if n["internal_missing"]:
        uncertain.append("internal_missing")
    notes.extend(k for k in ("terminal_missing", "chain_alias_atoms", "occupancy_disambiguated") if n[k])
    tier = "unresolved" if blocked else "sensitivity_review" if uncertain else "primary_review"
    return {
        "source_id": screen["source_id"],
        "tier": tier,
        "reader_pass": str(screen["first_rejection"] == ""),
        "blocking_reasons": "|".join(blocked),
        "sensitivity_reasons": "|".join(uncertain),
        "review_notes": "|".join(notes),
        **{k: deposit[k] for k in ("declared_positions", "ligand_atoms", "internal_missing", "terminal_missing")},
        **{k: screen[k] for k in ("extra_hetero", "pocket_partial")},
    }


def build_review(screens, deposits):
    queue = {}
    for row in screens:
        code = row["source_id"]
        if not code or code in queue or row["first_rejection"] is None:
            raise ValueError("Missing or duplicate screen record")
        queue[code] = row
    first = {}
    for row in deposits:
        code = row["source_id"]
        if code not in queue or row["major"] not in {"1", "2"}:
            raise ValueError("Unexpected deposit or revision")
        if row["major"] == "1":
            if code in first:
                raise ValueError("Duplicate first major version")
            first[code] = row
    if not queue or first.keys() != queue.keys():
        raise ValueError("Missing first major version")
    return [review(screen, first[code]) for code, screen in queue.items()]


def main():
    with (
        (AUDIT_DIR / "pocket-reference-audit.csv").open(newline="") as a,
        (AUDIT_DIR / "pocket-deposits.csv").open(newline="") as b,
    ):
        rows = build_review(csv.DictReader(a), csv.DictReader(b))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
