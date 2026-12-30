"""Summaries of historical receptor representation metadata."""

from __future__ import annotations

import csv
import sys
from statistics import median
from typing import Iterable, Mapping

_TIERS = {"primary_review", "sensitivity_review", "unresolved"}
_BOOLS = {"True", "False"}


def _integer(value: object, field: str, *, positive: bool) -> int:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an integer string")
    try:
        result = int(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be an integer string") from exc
    if str(result) != value or result < (1 if positive else 0):
        raise ValueError(f"{field} has an invalid integer value")
    return result


def summarize_mix(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    """Summarize queue and review groups using historical tabular metadata only."""
    validated: list[dict[str, object]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("each row must be a mapping")
        source_id = row.get("source_id")
        tier = row.get("tier")
        reader_pass = row.get("reader_pass")
        extra_hetero = row.get("extra_hetero")
        pocket_partial = row.get("pocket_partial")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source_id must be a nonempty string")
        if source_id in seen:
            raise ValueError("source_id values must be unique")
        if not isinstance(tier, str) or tier not in _TIERS:
            raise ValueError("tier is invalid")
        if any(
            not isinstance(value, str) or value not in _BOOLS for value in (reader_pass, extra_hetero, pocket_partial)
        ):
            raise ValueError("boolean fields must be 'True' or 'False'")
        seen.add(source_id)
        declared = _integer(row.get("declared_positions"), "declared_positions", positive=True)
        internal = _integer(row.get("internal_missing"), "internal_missing", positive=False)
        terminal = _integer(row.get("terminal_missing"), "terminal_missing", positive=False)
        if internal + terminal > declared:
            raise ValueError("missing positions exceed declared positions")
        validated.append(
            {
                "source_id": source_id,
                "tier": tier,
                "reader_pass": reader_pass,
                "declared_positions": declared,
                "ligand_atoms": _integer(row.get("ligand_atoms"), "ligand_atoms", positive=True),
                "internal_missing": internal,
                "terminal_missing": terminal,
                "extra_hetero": extra_hetero,
                "pocket_partial": pocket_partial,
            }
        )

    queue_declared_median = median(row["declared_positions"] for row in validated) if validated else None
    queue_ligand_median = median(row["ligand_atoms"] for row in validated) if validated else None
    groups = {
        "queue": validated,
        "reader_pass": [row for row in validated if row["reader_pass"] == "True"],
        "primary_review": [row for row in validated if row["tier"] == "primary_review"],
        "sensitivity_review": [row for row in validated if row["tier"] == "sensitivity_review"],
        "unresolved": [row for row in validated if row["tier"] == "unresolved"],
        "both_review": [row for row in validated if row["tier"] in {"primary_review", "sensitivity_review"}],
    }
    result: list[dict[str, object]] = []
    for group, members in groups.items():
        result.append(
            {
                "group": group,
                "n": len(members),
                "median_declared_positions": median(row["declared_positions"] for row in members) if members else None,
                "median_ligand_atoms": median(row["ligand_atoms"] for row in members) if members else None,
                "internal_gap_n": sum(row["internal_missing"] > 0 for row in members),
                "terminal_gap_n": sum(row["terminal_missing"] > 0 for row in members),
                "extra_hetero_n": sum(row["extra_hetero"] == "True" for row in members),
                "pocket_partial_n": sum(row["pocket_partial"] == "True" for row in members),
                "declared_above_queue_median_n": sum(
                    queue_declared_median is not None and row["declared_positions"] > queue_declared_median
                    for row in members
                ),
                "ligand_above_queue_median_n": sum(
                    queue_ligand_median is not None and row["ligand_atoms"] > queue_ligand_median for row in members
                ),
            }
        )
    return result


def main():
    from benchmarks.reference_tiers import AUDIT_DIR

    with (AUDIT_DIR / "pocket-review-tiers.csv").open(newline="") as stream:
        rows = summarize_mix(csv.DictReader(stream))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
