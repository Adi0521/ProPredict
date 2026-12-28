"""Offline shadow policy checks against the shared v1 fixture banks."""

import json
from pathlib import Path
from uuid import uuid4

import pytest

from benchmarks.candidate_replay import load_verified_record
from models.candidate_contract import CandidateContract
from orchestrator.capture_shadow import assess_eligibility, requested_identity

ROOT = Path(__file__).parent / "fixtures" / "candidate_contract"


@pytest.mark.parametrize("directory", [ROOT, ROOT / "recorded"])
def test_shadow_replays_shared_bank_with_and_without_complete_output(directory):
    request = json.loads((directory / "request.json").read_bytes())
    raw = load_verified_record(directory).model_dump()
    raw["decisions"] = ()
    bank = CandidateContract(**raw)
    incomplete, complete = bank.candidates
    decision = assess_eligibility(bank, request)
    assert decision.shadow_mode and decision.outcome == "unresolved"
    assert decision.considered_candidate_ids == (incomplete.candidate_id, complete.candidate_id)
    assert decision.selected_candidate_id == complete.candidate_id
    assert [(item.code, item.candidate_id) for item in decision.findings] == [
        ("identity_mismatch", incomplete.candidate_id),
        ("eligible", complete.candidate_id),
    ]
    assert decision.skipped_stages[0].reason_code == "identity_only"
    CandidateContract(**{**raw, "decisions": [decision]})

    raw["candidates"] = (incomplete,)
    raw["attempts"] = [a for a in bank.attempts if a.attempt_id != complete.attempt_id]
    missing = assess_eligibility(CandidateContract(**raw), request)
    assert missing.considered_candidate_ids == (incomplete.candidate_id,)
    assert missing.selected_candidate_id is None
    assert missing.policy_fingerprint == decision.policy_fingerprint


@pytest.mark.parametrize("status", ["failed", "partial", "succeeded"])
def test_shadow_does_not_rank_or_deduplicate_identical_retries(status):
    request = json.loads((ROOT / "request.json").read_bytes())
    raw = load_verified_record(ROOT).model_dump(mode="json")
    raw["decisions"] = []
    original = raw["candidates"][1]
    retry = {**original, "candidate_id": str(uuid4()), "attempt_id": str(uuid4())}
    raw["candidates"].append(retry)
    attempt = next(a for a in raw["attempts"] if a["attempt_id"] == original["attempt_id"])
    raw["attempts"].append({**attempt, "attempt_id": retry["attempt_id"]})
    if status != "succeeded":
        attempt.update(status=status, failure_reason="fixture")
    bank = CandidateContract(**raw)
    decision = assess_eligibility(bank, request)
    assert decision.considered_candidate_ids == tuple(item.candidate_id for item in bank.candidates)
    if status == "succeeded":
        assert decision.selected_candidate_id is None
        assert sum(item.code == "eligible" for item in decision.findings) == 2
    else:
        retained = [item.candidate_id for item in decision.findings if item.code == "retained_output"]
        assert retained == [bank.candidates[1].candidate_id]
        assert decision.selected_candidate_id == bank.candidates[2].candidate_id
    CandidateContract(**{**raw, "decisions": [decision]})


def test_request_identity_tracks_copies_and_ordered_ligands():
    context = {"protein_copies": 2, "ligands": [{"smiles": "second"}, {"smiles": "first"}]}
    assert requested_identity("seq", context) == {
        "sequence_identity": "seq",
        "assembly_identity": "A,B",
        "ligand_identity": '["second","first"]',
    }
    assert requested_identity("seq", {"protein_copies": 0}) is None
    assert requested_identity("seq", {"ligands": [{"name": "missing"}]}) is None
