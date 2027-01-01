"""Summarize bookkeeping feasibility for an explicitly attempted pilot ledger."""

from collections import Counter
from math import fsum

from benchmarks.offline_reader import OfflineEvaluation
from benchmarks.pilot_manifest import GROUP_FIELDS, PilotManifest, PilotSplit, PilotSystem
from models.candidate_contract import Attempt, AttemptStatus

_RESOURCE_FIELDS = ("wall_seconds", "gpu_seconds", "cost_usd")
_LABEL_REASONS = {"missing_label", "null_label"}
_MAPPING_REASONS = {"missing_request", "sequence_mismatch", "missing_ligand", "ambiguous_mapping", "identity_mismatch"}


def _independent_group_count(systems: tuple[PilotSystem, ...], eligible_ids: set[str]) -> int:
    """Count connected components across all must-link namespaces and rows."""
    parent = {system.system_id: system.system_id for system in systems}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    groups: dict[tuple[str, str], str] = {}
    for system in systems:
        for field in GROUP_FIELDS:
            key = (field, getattr(system, field))
            if key in groups:
                union(system.system_id, groups[key])
            else:
                groups[key] = system.system_id
    return len({find(system_id) for system_id in eligible_ids})


def _resource_report(attempts: list[Attempt], missing: int) -> dict:
    result = {}
    for name in _RESOURCE_FIELDS:
        measured = [value for a in attempts if (value := getattr(a.cost, name)) is not None]
        known = fsum(measured)
        unknown = len(attempts) - len(measured) + missing
        result[name] = {"known_sum": known, "unknown_count": unknown, "total": None if unknown else known}
    return result


def _summarize(evaluations: list[OfflineEvaluation], missing: int) -> dict:
    attempts = [attempt for item in evaluations for attempt in item.record.attempts]
    rows = [row for item in evaluations for row in item.candidates]
    reasons = Counter(reason for row in rows for reason in row.reasons)
    reasons.update(item.unresolved_reason for item in evaluations if item.unresolved_reason)
    reasons.update(f"failure:{a.failure_reason}" for a in attempts if a.failure_reason)
    if missing:
        reasons["missing_capture"] = missing
    return {
        "capture_count": len(evaluations),
        "missing_capture_count": missing,
        "actual_invocation_count": len(attempts),
        "candidate_output_count": len(rows),
        "eligible_output_count": sum(row.eligible for row in rows),
        "missing_label_count": sum(bool(_LABEL_REASONS.intersection(row.reasons)) for row in rows),
        "mapping_issue_count": sum(bool(_MAPPING_REASONS.intersection(row.reasons)) for row in rows),
        "failed_call_count": sum(a.status == AttemptStatus.FAILED for a in attempts),
        "partial_call_count": sum(a.status == AttemptStatus.PARTIAL for a in attempts),
        "cache_hit_count": reasons["cache_hit"],
        "reason_counts": dict(sorted(reasons.items())),
        "resource_coverage": _resource_report(attempts, missing),
    }


def summarize_pilot(manifest: PilotManifest, attempted: dict[str, tuple[OfflineEvaluation | None, ...]]) -> dict:
    """Count a launch once even if no capture is readable (an empty tuple).

    Supply one evaluation per capture after reconciling all comparisons.
    Use None for each known missing capture alongside any readable captures.
    The system ID must be the one used by the runtime.
    """
    eligible = {
        system.system_id
        for system in manifest.systems
        if system.split == PilotSplit.PILOT and system.reference_eligible
    }
    seen_attempts = set()
    systems = []
    all_evaluations = []
    for system_id, launches in sorted(attempted.items()):
        if system_id not in eligible:
            raise ValueError(f"Unknown, excluded, or non-pilot system in attempted ledger: {system_id}")
        evaluations = [item for item in launches if item is not None]
        missing = len(launches) - len(evaluations) if launches else 1
        runs = set()
        for evaluation in evaluations:
            record = evaluation.record
            if record.system_id != system_id:
                raise ValueError(f"Capture system {record.system_id!r} does not match ledger system {system_id!r}")
            if record.run_id in runs:
                raise ValueError(f"Run {record.run_id!r} is accounted more than once")
            runs.add(record.run_id)
            for attempt in record.attempts:
                if attempt.attempt_id in seen_attempts:
                    raise ValueError(f"Attempt {attempt.attempt_id} is accounted to multiple runs")
                seen_attempts.add(attempt.attempt_id)
        all_evaluations.extend(evaluations)
        systems.append(
            {
                "system_id": system_id,
                "planned_draw_count": manifest.planned_draws_per_system,
                **_summarize(evaluations, missing),
            }
        )
    missing = sum(row["missing_capture_count"] for row in systems)
    overall = _summarize(all_evaluations, missing)
    overall.update(
        enrolled_system_count=len(eligible),
        attempted_system_count=len(attempted),
        unattempted_system_count=len(eligible) - len(attempted),
        planned_draw_count=len(eligible) * manifest.planned_draws_per_system,
    )
    return {
        "manifest_version": manifest.manifest_version,
        "eligibility_version": manifest.eligibility_version,
        "split_policy_version": manifest.split_policy_version,
        "ready": manifest.ready,
        "overall": overall,
        "conservative_independent_group_count": _independent_group_count(manifest.systems, eligible),
        "attempted_conservative_independent_group_count": _independent_group_count(manifest.systems, set(attempted)),
        "systems": systems,
    }
