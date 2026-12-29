"""Integrity checks for the offline candidate contract reader."""

import hashlib
import json
import shutil
from pathlib import Path
from uuid import UUID

import pytest

from benchmarks.candidate_reference import OfflineReference
from benchmarks.candidate_replay import load_verified_record
from benchmarks.offline_reader import IdentityMapping, read_offline_capture

ROOT = Path(__file__).parent / "fixtures" / "candidate_contract"


def key(record, index=1):
    candidate = record.candidates[index]
    return dict(
        system_id=record.system_id, candidate_id=candidate.candidate_id, structure_hash=candidate.structure_hash
    )


@pytest.mark.parametrize("directory", [ROOT, ROOT / "recorded"])
def test_reads_both_fixture_contracts(directory):
    bank = load_verified_record(directory)
    references = tuple(OfflineReference(**key(bank, i), reference_label=True) for i in (0, 1))
    result = read_offline_capture(directory, references)
    assert result.record == bank
    assert len(result.attempts) == 3
    (failed,) = [row for row in result.attempts if row.status == "failed"]
    assert failed.reason and failed.candidate_ids == ()
    incomplete, complete = result.candidates
    assert incomplete.reasons == ("missing_ligand",) and incomplete.reference_label is None
    assert complete.reasons == () and complete.reference_label is True
    assert complete.candidate_id == bank.candidates[1].candidate_id
    assert result.unresolved_reason is None
    assert [row.eligible for row in result.candidates] == [False, True]


def test_capture_manifest_is_checked(tmp_path):
    directory = tmp_path / "capture"
    shutil.copytree(ROOT / "recorded", directory)
    manifest = {
        "status": "complete",
        "schema_version": "1.0.0",
        "run_id": "recorded-run",
        "system_id": "recorded-system",
        "contract_sha256": "0" * 64,
        "attempt_count": 3,
        "candidate_count": 2,
        "decision_count": 1,
        "shadow_decision_count": 0,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="contract_sha256"):
        read_offline_capture(directory)
    manifest["status"] = "running"
    manifest["contract_sha256"] = hashlib.sha256((directory / "contract.json").read_bytes()).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="not complete"):
        read_offline_capture(directory)


def test_every_reference_is_validated_before_join():
    record = load_verified_record(ROOT)
    good = OfflineReference(**key(record), reference_label=False)
    assert read_offline_capture(ROOT, (good,)).candidates[1].reference_label is False
    for bad in (
        good.model_copy(update={"system_id": "unknown"}),
        good.model_copy(update={"candidate_id": UUID(int=99)}),
        good.model_copy(update={"structure_hash": "f" * 64}),
    ):
        with pytest.raises(ValueError, match="system ID|candidate UUID|structure hash"):
            read_offline_capture(ROOT, (good, bad))
    with pytest.raises(ValueError, match="Duplicate"):
        read_offline_capture(ROOT, (good, good))
    with pytest.raises(ValueError, match="Duplicate"):
        read_offline_capture(ROOT, (good, good.model_copy(update={"reference_label": True})))


def test_fixture_request_cannot_be_overridden_with_winner_identity():
    changed = json.loads((ROOT / "request.json").read_bytes())
    changed["ligand_identity"] = None
    with pytest.raises(ValueError, match="Request differs"):
        read_offline_capture(ROOT, request=changed)


def test_candidate_ids_are_exact_even_when_bytes_match():
    record = load_verified_record(ROOT)
    candidate = record.candidates[0]
    alias = UUID(int=90)
    reference = OfflineReference(
        system_id=record.system_id,
        candidate_id=alias,
        structure_hash=candidate.structure_hash,
        reference_label=None,
    )
    with pytest.raises(ValueError, match="Unknown candidate"):
        read_offline_capture(ROOT, (reference,))
    assert len(read_offline_capture(ROOT).candidates) == 2


def test_artifact_bytes_are_checked_by_reader(tmp_path):
    directory = tmp_path / "fixture"
    shutil.copytree(ROOT, directory)
    artifact = directory / "protein.json"
    artifact.write_bytes(artifact.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest mismatch"):
        read_offline_capture(directory)


def test_missing_and_null_are_distinct_from_false():
    record = load_verified_record(ROOT)
    unknown = OfflineReference(**key(record), reference_label=None)
    assert read_offline_capture(ROOT).candidates[1].reasons == ("missing_label",)
    assert read_offline_capture(ROOT, (unknown,)).candidates[1].reasons == ("null_label",)
    assert read_offline_capture(ROOT, (unknown,)).unresolved_reason == "no_resolved_labels"


def test_loss_of_complete_output_preserves_all_attempts(tmp_path):
    directory = tmp_path / "fixture"
    shutil.copytree(ROOT, directory)
    path = directory / "contract.json"
    raw = json.loads(path.read_bytes())
    raw["decisions"] = []
    raw["candidates"].pop()
    raw["attempts"][1].update(status="failed", failure_reason="Output lost")
    path.write_text(json.dumps(raw))
    result = read_offline_capture(directory)
    assert len(result.attempts) == 3 and len(result.candidates) == 1
    assert result.unresolved_reason == "no_eligible_candidates"
    assert result.attempts[1].reason == "Output lost"


@pytest.mark.parametrize("status", ["failed", "partial", "succeeded"])
def test_identical_outputs_keep_distinct_ownership(tmp_path, status):
    directory = tmp_path / "fixture"
    shutil.copytree(ROOT, directory)
    path = directory / "contract.json"
    raw = json.loads(path.read_bytes())
    original = raw["candidates"][1]
    attempt = raw["attempts"][2]
    if status == "succeeded":
        attempt["failure_reason"] = None
    attempt["status"] = status
    raw["candidates"].append(
        {**original, "candidate_id": str(UUID(int=123)), "attempt_id": attempt["attempt_id"], "output_rank": 1}
    )
    path.write_text(json.dumps(raw))
    bank = load_verified_record(directory)
    refs = tuple(OfflineReference(**key(bank, i), reference_label=i == 1) for i in (1, 2))
    evaluation = read_offline_capture(directory, refs)
    _, success, duplicate = evaluation.candidates
    assert success.structure_hash == duplicate.structure_hash
    assert success.candidate_id != duplicate.candidate_id
    assert success.reference_label is True and success.output_rank == 0
    assert duplicate.output_rank == 1 and evaluation.attempts[2].candidate_ids == (duplicate.candidate_id,)
    if status == "succeeded":
        assert duplicate.reference_label is False and not duplicate.reasons
    else:
        assert duplicate.reference_label is None and duplicate.reasons == (f"attempt_{status}",)


def test_declared_equivalence_and_ambiguous_mapping(tmp_path):
    directory = tmp_path / "fixture"
    shutil.copytree(ROOT, directory)
    bank = load_verified_record(directory)
    ref = OfflineReference(**key(bank), reference_label=True)
    request = json.loads((directory / "request.json").read_bytes())
    request.update(assembly_identity="alternate", ligand_identity="equivalent")
    (directory / "request.json").write_text(json.dumps(request))
    mapping = IdentityMapping(**key(bank), assembly_identity="alternate", ligand_identity="equivalent")

    def evaluate(*mappings):
        return read_offline_capture(directory, (ref,), identity_mappings=mappings).candidates[1]

    assert evaluate().reasons == ("identity_mismatch",)
    assert evaluate(mapping).reference_label is True
    assert evaluate(mapping, mapping).reasons == ()
    conflict = mapping.model_copy(update={"assembly_identity": "other"})
    assert evaluate(mapping, conflict).reasons == ("ambiguous_mapping",)
    assert evaluate(conflict, mapping).reference_label is None
    with pytest.raises(ValueError, match="structure hash"):
        evaluate(mapping.model_copy(update={"structure_hash": "f" * 64}))
    with pytest.raises(ValueError, match="add or remove"):
        evaluate(mapping.model_copy(update=key(bank, 0)))
