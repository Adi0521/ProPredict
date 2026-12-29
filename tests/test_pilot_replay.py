"""Reconcile offline labels against the same producer bank."""

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from benchmarks.candidate_reference import OfflineReference
from benchmarks.candidate_replay import load_verified_record
from benchmarks.offline_reader import read_offline_capture
from benchmarks.pilot_replay import reconcile_offline_comparisons
from models.candidate_contract import AttemptStatus

ROOT = Path(__file__).parent / "fixtures" / "candidate_contract"


def _evaluation(directory: Path, label: bool):

    record = load_verified_record(directory)
    references = tuple(
        OfflineReference(
            system_id=record.system_id,
            candidate_id=candidate.candidate_id,
            structure_hash=candidate.structure_hash,
            reference_label=label,
        )
        for candidate in record.candidates
    )
    return read_offline_capture(directory, references)


@pytest.mark.parametrize("fixture", [ROOT, ROOT / "recorded"], ids=["synthetic", "recorded"])
def test_reconcile_ignores_order_and_labels_but_keeps_candidate_ids(fixture):
    first = _evaluation(fixture, True)
    second = _evaluation(fixture, False)
    shuffled = second.record.model_copy(
        update={
            "attempts": tuple(reversed(second.record.attempts)),
            "candidates": tuple(reversed(second.record.candidates)),
        }
    )
    second = replace(
        second,
        record=shuffled,
        attempts=tuple(reversed(second.attempts)),
        candidates=tuple(reversed(second.candidates)),
    )
    assert reconcile_offline_comparisons({"a": first, "b": second})["a"] is first
    assert len({row.candidate_id for row in first.candidates}) == len(first.candidates)


@pytest.mark.parametrize(
    "change",
    [
        "run",
        "system",
        "attempt_id",
        "status",
        "attempt_count",
        "candidate_id",
        "missing_candidate",
        "extra_candidate",
        "duplicate_candidate",
        "owner",
        "rank",
        "structure",
        "evidence",
        "eligible",
    ],
)
def test_reconcile_rejects_producer_bank_changes(change):
    first = _evaluation(ROOT, True)
    second = _evaluation(ROOT, False)
    record = second.record
    if change == "run":
        record = record.model_copy(update={"run_id": "other-run"})
    elif change == "system":
        record = record.model_copy(update={"system_id": "other-system"})
    elif change in {"attempt_id", "status", "attempt_count"}:
        attempt = record.attempts[0]
        if change == "attempt_id":
            attempt = attempt.model_copy(update={"attempt_id": first.record.attempts[-1].attempt_id})
        elif change == "status":
            attempt = attempt.model_copy(update={"status": AttemptStatus.FAILED})
        attempts = record.attempts[:-1] if change == "attempt_count" else (attempt, *record.attempts[1:])
        record = record.model_copy(update={"attempts": attempts})
    elif change in {"missing_candidate", "extra_candidate", "duplicate_candidate"}:
        if change == "missing_candidate":
            candidates = record.candidates[:-1]
        elif change == "duplicate_candidate":
            candidates = (*record.candidates, record.candidates[0])
        else:
            candidates = (*record.candidates, record.candidates[0].model_copy(update={"candidate_id": uuid4()}))
        record = record.model_copy(update={"candidates": candidates})
    else:
        candidate = record.candidates[0]
        if change == "candidate_id":
            candidate = candidate.model_copy(update={"candidate_id": uuid4()})
        elif change == "owner":
            candidate = candidate.model_copy(update={"attempt_id": record.attempts[-1].attempt_id})
        elif change == "rank":
            candidate = candidate.model_copy(update={"output_rank": 90})
        elif change == "structure":
            candidate = candidate.model_copy(update={"structure_hash": "0" * 64})
        elif change == "evidence":
            artifact = candidate.confidence_artifacts[0].model_copy(update={"sha256": "0" * 64})
            candidate = candidate.model_copy(
                update={"confidence_artifacts": (artifact, *candidate.confidence_artifacts[1:])}
            )
        candidates = (candidate, *record.candidates[1:])
        record = record.model_copy(update={"candidates": candidates})
    second = replace(second, record=record)
    if change == "eligible":
        rows = tuple(
            replace(row, reasons=("identity_mismatch",)) if row.eligible else replace(row, reasons=())
            for row in second.candidates
        )
        second = replace(second, candidates=rows)
    with pytest.raises(ValueError):
        reconcile_offline_comparisons({"reference": first, "changed": second})


def test_reconcile_requires_two_comparisons():
    with pytest.raises(ValueError, match="At least two"):
        reconcile_offline_comparisons({"only": _evaluation(ROOT, True)})


def test_identical_bytes_with_distinct_candidate_ids_are_retained():

    evaluation = _evaluation(ROOT, True)
    original = evaluation.record.candidates[0]
    clone_id = uuid4()
    clone = original.model_copy(update={"candidate_id": clone_id, "output_rank": 1})
    record = evaluation.record.model_copy(update={"candidates": (*evaluation.record.candidates, clone)})
    source_row = next(row for row in evaluation.candidates if row.candidate_id == original.candidate_id)
    rows = (*evaluation.candidates, replace(source_row, candidate_id=clone_id, output_rank=1))
    first, *others = evaluation.attempts
    owner = replace(first, candidate_ids=(*first.candidate_ids, clone_id))
    duplicated = replace(evaluation, record=record, attempts=(owner, *others), candidates=rows)
    result = reconcile_offline_comparisons({"first": duplicated, "second": duplicated})
    bank = result["first"].record.candidates
    same_bytes = [candidate for candidate in bank if candidate.structure_hash == original.structure_hash]
    assert len(same_bytes) >= 2
    assert len({candidate.candidate_id for candidate in same_bytes}) == len(same_bytes)


def test_missing_ineligible_row_and_failed_attempt_are_detected_even_if_raw_record_is_intact():
    original = _evaluation(ROOT, False)
    assert not original.candidates[0].eligible
    assert not original.attempts[-1].candidate_ids
    for changed in (
        replace(original, candidates=original.candidates[1:]),
        replace(original, attempts=original.attempts[:-1]),
        replace(original, candidates=(*original.candidates, original.candidates[0])),
    ):
        with pytest.raises(ValueError, match="IDs differ"):
            reconcile_offline_comparisons({"first": original, "second": changed})
