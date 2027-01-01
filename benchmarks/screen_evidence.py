"""Run the same source-only checks for every direct roster match."""

import gzip
from pathlib import Path

from benchmarks.component_roles import component_record
from benchmarks.plinder_review import assess_files, source_paths
from benchmarks.reference_positions import position_map
from benchmarks.reference_termini import terminal_evidence


def resolve_files(root: Path, row):
    """Resolve pinned files independently across the original and incremental captures."""
    roots = [root, *(root / name for name in ("other-single", "astex", "foldbench", "unified"))]
    return tuple(
        next((p for p in paths if p.is_file()), paths[-1])
        for paths in zip(*(source_paths(row, base) for base in roots), strict=True)
    )


def evaluate(row, paths, annotations, policy):
    """Preserve the original source tier even when downstream interpretation is on hold."""
    try:
        result, cif = assess_files(row, *paths, exact_revision=True, policy=policy)
    except (ValueError, KeyError, IndexError, EOFError, gzip.BadGzipFile) as error:
        result = dict(
            source_tier="unresolved",
            blocking_reasons=f"invalid_source:{type(error).__name__}",
            sensitivity_reasons="",
            review_notes="",
        )
    evidence = {k: result[k] for k in ("source_tier", "blocking_reasons", "sensitivity_reasons", "review_notes")}
    evidence.update(terminal_route="", component_route="", companions="", target_cofactor="", holds="")
    if result["source_tier"] != "primary_review":
        return evidence

    holds = []
    try:
        positions = position_map(cif)
        terminal = "complete"
        if "terminal_missing" in result["review_notes"].split("|"):
            terminal = terminal_evidence(cif, positions)["route"]
        evidence["terminal_route"] = terminal
    except (KeyError, ValueError, IndexError) as error:
        holds.append(f"construct:{error}")
        evidence["terminal_route"] = "mapping_hold"
    try:
        component = component_record(row.source, row.system_id, result["review_notes"], cif, annotations)
        evidence.update(
            component_route=component["review_route"],
            companions=component["companions"],
            target_cofactor=component["target_cofactor"],
        )
    except (KeyError, ValueError, IndexError) as error:
        holds.append(f"components:{error}")
        evidence["component_route"] = "component_hold"
    evidence["holds"] = "|".join(holds)
    return evidence
