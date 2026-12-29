"""Reconcile repeated offline reads of one captured producer bank."""

from collections import Counter

from benchmarks.offline_reader import OfflineEvaluation


def _bank(evaluation: OfflineEvaluation):
    """Check the comparison's rows against the source, including rows with no label."""
    record = evaluation.record
    attempts = {item.attempt_id: item for item in record.attempts}
    candidates = {item.candidate_id: item for item in record.candidates}
    if len(attempts) != len(record.attempts) or len(candidates) != len(record.candidates):
        raise ValueError("Duplicate attempt or candidate ID")
    if Counter(row.attempt_id for row in evaluation.attempts) != Counter(attempts.keys()):
        raise ValueError("Comparison attempt IDs differ from capture")
    if Counter(row.candidate_id for row in evaluation.candidates) != Counter(candidates.keys()):
        raise ValueError("Comparison candidate IDs differ from capture")

    outputs = {key: set() for key in attempts}
    eligible = set()
    for row in evaluation.candidates:
        source = candidates[row.candidate_id]
        if row.attempt_id not in attempts or (row.attempt_id, row.output_rank, row.structure_hash) != (
            source.attempt_id,
            source.output_rank,
            source.structure_hash,
        ):
            raise ValueError("Candidate ownership, rank or digest differs from capture")
        outputs[row.attempt_id].add(row.candidate_id)
        if row.eligible:
            eligible.add(row.candidate_id)
    for row in evaluation.attempts:
        if row.status != attempts[row.attempt_id].status or Counter(row.candidate_ids) != Counter(
            outputs[row.attempt_id]
        ):
            raise ValueError("Attempt status or outputs differ from capture")

    # Compare the complete immutable metadata. Evidence order is immaterial,
    # but dropping a repeated reference must still be detectable.
    evidence = {
        key: (item.model_copy(update={"confidence_artifacts": ()}), Counter(item.confidence_artifacts))
        for key, item in candidates.items()
    }
    return attempts, evidence, eligible


def reconcile_offline_comparisons(comparisons: dict[str, OfflineEvaluation]) -> dict[str, OfflineEvaluation]:
    """Require the same producer records and eligibility, independent of labels and order."""
    if len(comparisons) < 2:
        raise ValueError("At least two offline comparisons are required")
    if any(not name.strip() for name in comparisons):
        raise ValueError("Comparison names must not be empty")

    entries = iter(comparisons.items())
    _, first = next(entries)
    attempts, evidence, eligible = _bank(first)
    for name, evaluation in entries:
        if (evaluation.record.run_id, evaluation.record.system_id) != (first.record.run_id, first.record.system_id):
            raise ValueError(f"Comparison {name!r} has a different run or system")
        actual_attempts, actual_evidence, actual_eligible = _bank(evaluation)
        if actual_attempts != attempts:
            raise ValueError(f"Comparison {name!r} has different attempts")
        if actual_evidence != evidence:
            raise ValueError(f"Comparison {name!r} has different candidates or evidence")
        if actual_eligible != eligible:
            raise ValueError(f"Comparison {name!r} has a different eligible candidate set")
    return comparisons
