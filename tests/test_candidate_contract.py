"""Offline contract regression tests with synthetic, backend-independent artifacts."""

import json
from copy import deepcopy
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import ValidationError

from benchmarks.candidate_replay import load_verified_record
from models.candidate_contract import CandidateContract, ResourceCost

ROOT = Path(__file__).parent / "fixtures" / "candidate_contract"
REQUEST = json.loads((ROOT / "request.json").read_bytes())
UNKNOWN = str(UUID(int=999))


@pytest.fixture
def data():
    return json.loads((ROOT / "contract.json").read_bytes())


def test_shared_replay():
    record = load_verified_record(ROOT)
    assert CandidateContract.model_validate_json(record.model_dump_json()) == record
    assert [a.status for a in record.attempts] == ["succeeded", "succeeded", "failed"]
    assert record.attempts[2].failure_reason == "Synthetic timeout"
    assert [c.attempt_id for c in record.candidates] == [a.attempt_id for a in record.attempts[:2]]
    (match,) = record.eligible_candidates(**REQUEST)
    assert match == record.candidates[1]
    assert record.decisions[0].selected_candidate_id == match.candidate_id
    assert record.decisions[0].outcome == "unresolved"

    for candidate, expected in zip(record.candidates, (0.94, 0.72), strict=True):
        structure = candidate.structure_artifact
        raw = (ROOT / structure.uri).read_bytes()
        structure.verify_bytes(raw)
        assert sha256(raw).hexdigest() == candidate.structure_hash
        for key in REQUEST:
            assert json.loads(raw)[key] == getattr(candidate, key)
        (score,) = candidate.confidence_artifacts
        confidence = (ROOT / score.uri).read_bytes()
        score.verify_bytes(confidence)
        assert score.units == "fraction"
        assert json.loads(confidence) == {"structure_hash": candidate.structure_hash, "value": expected}
        with pytest.raises(ValueError, match="digest mismatch"):
            score.verify_bytes(confidence + b" ")


def test_no_match_after_loss_of_complex(data):
    # Replay before selection. Keep the failed invocation in the denominator.
    data["decisions"] = []
    data["candidates"].pop()
    data["attempts"][1].update(status="failed", failure_reason="Output lost")
    record = CandidateContract(**data)
    assert len(record.attempts) == 3
    assert record.matching_candidates(**REQUEST) == ()
    assert record.eligible_candidates(**REQUEST) == ()


@pytest.mark.parametrize("key", REQUEST)
def test_match_requires_each_identity(data, key):
    assert not CandidateContract(**data).matching_candidates(**{**REQUEST, key: "different"})


def test_failure_only_run(data):
    data["attempts"] = data["attempts"][-1:]
    data["candidates"] = []
    data["decisions"][0].update(considered_candidate_ids=[], selected_candidate_id=None, findings=[])
    record = CandidateContract(**data)
    assert CandidateContract.model_validate_json(record.model_dump_json()) == record
    assert not record.matching_candidates(**REQUEST)


def test_record_is_frozen_and_normalizes_time(data):
    data["attempts"][0]["started_at"] = "2026-01-01T02:00:00+02:00"
    record = CandidateContract(**data)
    attempt = record.attempts[0]
    assert attempt.started_at.utcoffset() == timedelta(0)
    assert attempt.finished_at - attempt.started_at == timedelta(seconds=1)
    assert attempt.cost.cpu_seconds is None
    assert attempt.cost.gpu_seconds == 0
    with pytest.raises(ValidationError, match="frozen"):
        record.decisions[0].reason = "replaced"


@pytest.mark.parametrize(
    "field,value",
    [
        ("wall_seconds", -1),
        ("cpu_seconds", float("nan")),
        ("gpu_seconds", float("inf")),
        ("peak_memory_bytes", True),
        ("cost_usd", -0.1),
    ],
)
def test_invalid_measurements(field, value):
    with pytest.raises(ValidationError):
        ResourceCost(**{field: value})


@pytest.mark.parametrize("section", ["attempts", "candidates", "decisions"])
def test_duplicate_ids(data, section):
    data[section].append(deepcopy(data[section][0]))
    with pytest.raises(ValidationError, match=f"Duplicate {section[:-1]} ID"):
        CandidateContract(**data)


@pytest.mark.parametrize("section", ["attempts", "decisions"])
@pytest.mark.parametrize("key", ["run_id", "system_id"])
def test_scope_mismatch(data, section, key):
    data[section][0][key] = "foreign"
    with pytest.raises(ValidationError, match="different run or system"):
        CandidateContract(**data)


@pytest.mark.parametrize(
    "section,changes,error",
    [
        ("attempts", {"status": "failed"}, "failure_reason"),
        ("attempts", {"status": "partial"}, "failure_reason"),
        ("attempts", {"started_at": "2026-01-01T00:00:02Z"}, "precedes"),
        ("attempts", {"started_at": "2026-01-01T00:00:00"}, "timezone"),
        ("candidates", {"attempt_id": UNKNOWN}, "unknown attempt"),
        ("candidates", {"parent_candidate_id": UNKNOWN}, "unknown parent"),
        ("candidates", {"structure_hash": "f" * 64}, "structure_hash must match"),
        ("candidates", {"output_rank": -1}, "output_rank"),
        ("decisions", {"considered_candidate_ids": [UNKNOWN], "selected_candidate_id": UNKNOWN}, "considers unknown"),
        ("decisions", {"selected_candidate_id": UNKNOWN}, "among the considered"),
        ("decisions", {"outcome": "supported_within_scope", "selected_candidate_id": None}, "requires a selected"),
        ("decisions", {"reason": "  "}, "reason"),
        ("decisions", {"shadow_mode": "false"}, "shadow_mode"),
        ("decisions", {"reference_label": True}, "Extra inputs"),
    ],
)
def test_invalid_record(data, section, changes, error):
    data[section][0].update(changes)
    with pytest.raises(ValidationError, match=error):
        CandidateContract(**data)


def test_invalid_version_and_offline_fields(data):
    for changes in ({"schema_version": "2.0.0"}, {"reference_label": False}, {"reference_label": True}):
        with pytest.raises(ValidationError, match=next(iter(changes))):
            CandidateContract(**{**data, **changes})


def test_decision_references(data):
    decision = data["decisions"][0]
    decision["findings"][0]["candidate_id"] = UNKNOWN
    with pytest.raises(ValidationError, match="references unknown candidate"):
        CandidateContract(**data)
    decision["findings"] = []
    decision["considered_candidate_ids"] *= 2
    with pytest.raises(ValidationError, match="Duplicate considered"):
        CandidateContract(**data)


def test_success_needs_output(data):
    data["decisions"] = []
    data["candidates"].pop()
    with pytest.raises(ValidationError, match="has no candidates"):
        CandidateContract(**data)


def test_multiple_outputs_shared_digest_and_rank_scope(data):
    first = data["candidates"][0]
    duplicate = dict(first, candidate_id=UNKNOWN, output_rank=1)
    data["candidates"].append(duplicate)
    assert len(CandidateContract(**data).candidates) == 3
    duplicate["output_rank"] = 0
    with pytest.raises(ValidationError, match="Duplicate output rank"):
        CandidateContract(**data)
    first["output_rank"] = duplicate["output_rank"] = None
    assert len(CandidateContract(**data).candidates) == 3


def test_lineage_order_and_cycles(data):
    child, parent = data["candidates"]
    child["parent_candidate_id"] = parent["candidate_id"]
    CandidateContract(**data)
    parent["parent_candidate_id"] = child["candidate_id"]
    with pytest.raises(ValidationError, match="Cycle"):
        CandidateContract(**data)
    parent["parent_candidate_id"] = parent["candidate_id"]
    with pytest.raises(ValidationError, match="own parent"):
        CandidateContract(**data)


def test_partial_output_preserves_missing_confidence(data):
    data["attempts"][1].update(status="partial", failure_reason="Confidence unavailable")
    data["candidates"][1]["confidence_artifacts"] = []
    data["decisions"][0]["selected_candidate_id"] = None
    record = CandidateContract(**data)
    (match,) = record.matching_candidates(**REQUEST)
    assert match.confidence_artifacts == ()
    assert CandidateContract.model_validate_json(record.model_dump_json()) == record


@pytest.mark.parametrize("status", ["failed", "partial"])
def test_retained_output_is_auditable_but_cannot_be_selected(data, status):
    data["attempts"][1].update(status=status, failure_reason="Interrupted after output")
    with pytest.raises(ValidationError, match="must select from a successful attempt"):
        CandidateContract(**data)

    data["decisions"][0]["selected_candidate_id"] = None
    record = CandidateContract(**data)
    assert record.matching_candidates(**REQUEST) == (record.candidates[1],)
    assert record.eligible_candidates(**REQUEST) == ()
    assert record.candidates[1].candidate_id in record.decisions[0].considered_candidate_ids
    assert CandidateContract.model_validate_json(record.model_dump_json()) == record


def test_failed_duplicate_does_not_hide_successful_output(data):
    first_match = data["candidates"][1]
    data["candidates"].insert(0, dict(first_match, candidate_id=UNKNOWN, attempt_id=data["attempts"][2]["attempt_id"]))
    record = CandidateContract(**data)
    assert len(record.matching_candidates(**REQUEST)) == 2
    assert record.eligible_candidates(**REQUEST) == (record.candidates[2],)


def test_swapped_structure_bytes_fail_verification(data):
    first, second = CandidateContract(**data).candidates
    with pytest.raises(ValueError, match="digest mismatch"):
        first.structure_artifact.verify_bytes((ROOT / second.structure_artifact.uri).read_bytes())


def test_version_is_required(data):
    del data["schema_version"]
    with pytest.raises(ValidationError, match="schema_version"):
        CandidateContract(**data)
