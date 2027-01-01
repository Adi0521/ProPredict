"""Run both shared fixture banks through the prediction boundary without services."""

import io
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

import config
from benchmarks.candidate_reference import OfflineReference
from benchmarks.candidate_replay import load_verified_record
from benchmarks.offline_reader import read_offline_capture
from benchmarks.pilot_replay import reconcile_offline_comparisons
from models.schemas import StructurePrediction
from orchestrator import capture, scoring, tasks
from orchestrator.backends import boltz, esmfold

ROOT = Path(__file__).parent / "fixtures" / "candidate_contract"


def synthetic_calls(bank, monkeypatch):
    """Keep the deliberately higher-scoring incomplete output and the final timeout."""

    @capture.record_backend("synthetic")
    def replay(sequence, seed=0, context=None):
        if seed == 3:
            raise RuntimeError("Synthetic timeout")
        candidate = bank.candidates[0 if context is None else 1]
        structure = candidate.structure_artifact
        (confidence,) = candidate.confidence_artifacts
        raw = (ROOT / structure.uri).read_bytes()
        scores = (ROOT / confidence.uri).read_bytes()
        pending = capture.active_attempt.get()
        if pending is not None:
            # The synthetic assembly-A denotes the single chain A in the runtime request.
            pending.assembly = candidate.assembly_identity.removeprefix("assembly-")
            pending.ligand = candidate.ligand_identity
            pending.preserve(io.BytesIO(raw), structure.uri, candidate.output_rank, "structure", structure.units)
            pending.preserve(
                io.BytesIO(scores), confidence.uri, candidate.output_rank, confidence.artifact_type, confidence.units
            )
        value = json.loads(scores)["value"] * 100
        return StructurePrediction(
            structure_pdb=raw.decode(), model_name=structure.uri, seed=seed, plddt_scores=[value], mean_plddt=value
        )

    monkeypatch.setattr(tasks, "call_esmfold_api", replay)
    monkeypatch.setattr(tasks, "call_boltz", replay)


def recorded_calls(bank, monkeypatch):
    """Replay the recorded PDB, preflight failure and successful native files in order."""
    directory = ROOT / "recorded"
    first, last = bank.candidates

    # Keep both adapters in the call path. Replace the model and CLI with the
    # recorded files and report the fixture's build labels on every replay.
    model = Mock()
    model.parameters.side_effect = lambda: iter([Mock(device="cpu")])
    model.output_to_pdb.return_value = [(directory / first.structure_artifact.uri).read_bytes().decode()]
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    monkeypatch.setattr(esmfold, "ESMFOLD_LOCAL", True)
    monkeypatch.setattr(esmfold, "ESMFOLD_MODEL_NAME", bank.attempts[0].backend_version)
    monkeypatch.setattr(esmfold, "_get_esmfold_local", lambda: (model, Mock(return_value={})))

    def replay(sequence, context, seed):
        if seed == 2:
            context = {"ligands": [{"name": "demo"}]}
        return boltz.call_boltz(sequence, context=context, seed=seed)

    def files(cmd, **kwargs):
        output = Path(cmd[cmd.index("--out_dir") + 1]) / "predictions" / "input"
        output.mkdir(parents=True)
        for ref in (last.structure_artifact, *last.confidence_artifacts):
            (output / ref.uri).write_bytes((directory / ref.uri).read_bytes())
        return subprocess.CompletedProcess(cmd, 0, stderr="")

    monkeypatch.setattr(tasks, "call_boltz", replay)
    monkeypatch.setattr(boltz.subprocess, "run", files)
    monkeypatch.setattr(boltz, "get_boltz_build_info", lambda: {"label": bank.attempts[-1].backend_version})


def assert_replayed_outputs(record, bank):
    owners = {}
    for replayed, source in zip(record.attempts, bank.attempts, strict=True):
        owners[replayed.attempt_id] = source.attempt_id
        assert replayed.status == source.status
        assert replayed.backend_version == source.backend_version
        assert replayed.cost.wall_seconds >= 0 and replayed.cost.gpu_seconds is None
    for saved, original in zip(record.candidates, bank.candidates, strict=True):
        assert owners[saved.attempt_id] == original.attempt_id
        assert saved.structure_hash == original.structure_hash
        assert saved.output_rank == original.output_rank
        assert saved.structure_artifact.units == original.structure_artifact.units
        assert sorted((r.artifact_type, r.sha256, r.units) for r in saved.confidence_artifacts) == sorted(
            (r.artifact_type, r.sha256, r.units) for r in original.confidence_artifacts
        )


@pytest.fixture(params=[(ROOT, synthetic_calls), (ROOT / "recorded", recorded_calls)], ids=["synthetic", "recorded"])
def replay_case(request, tmp_path, monkeypatch):
    directory, install = request.param
    bank = load_verified_record(directory)
    identity = json.loads((directory / "request.json").read_bytes())
    install(bank, monkeypatch)
    for flag in ("AGENT_ENABLED", "ROSETTAFOLD_ENABLED", "OPENFOLD_ENABLED", "OPENMM_ENABLED", "GROMACS_ENABLED"):
        monkeypatch.setattr(tasks, flag, False)
    monkeypatch.setattr(tasks, "BOLTZ_ENABLED", True)
    monkeypatch.setattr(tasks, "ENSEMBLE_NUM_SEEDS", 2)
    monkeypatch.setattr(tasks, "REFINEMENT_MAX_ITERATIONS", 0)
    monkeypatch.setattr(tasks, "align_and_compare_structures", lambda _: {})
    monkeypatch.setattr(scoring, "count_clashes", lambda _: 0)
    monkeypatch.setattr(scoring, "PLDDT_ACCEPT_THRESHOLD", 75)
    monkeypatch.setattr(tasks, "datetime", Mock(utcnow=Mock(return_value=datetime(2026, 1, 1))))

    def run(mode):
        root = tmp_path / mode
        monkeypatch.setattr(config, "CANDIDATE_CAPTURE_DIR", str(root))
        monkeypatch.setattr(config, "CANDIDATE_CAPTURE_ENABLED", mode != "off")
        monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", mode == "shadow")
        monkeypatch.setattr(tasks, "random", Mock(randint=Mock(side_effect=[2, 3])))
        redis = Mock()
        redis.get.return_value = None
        monkeypatch.setattr(tasks, "_get_redis", lambda: redis)
        request = {
            "run_id": bank.run_id,
            "sequence": identity["sequence_identity"],
            "context": {"ligands": [{"smiles": identity["ligand_identity"]}]},
        }
        events = []
        result = tasks._run_prediction_core(request, lambda *event: events.append(event))
        assert result["status"] == "completed" and result["total_seeds_tried"] == 2
        redis.setex.assert_called_once()
        assert json.loads(redis.setex.call_args.args[2]) == result
        return result, events, redis.mock_calls

    return directory, bank, identity, run


def test_runtime_fixture_parity(tmp_path, replay_case):
    directory, bank, _, run = replay_case
    baseline = run("off")
    assert not (tmp_path / "off").exists()
    result = baseline[0]
    winner = result["predictions"].index(result["ensemble_result"])
    for mode in ("capture", "shadow"):
        assert run(mode) == baseline
        (manifest,) = (tmp_path / mode).glob("*/manifest.json")
        assert json.loads(manifest.read_bytes())["status"] == "complete"
        record = load_verified_record(manifest.parent)
        assert_replayed_outputs(record, bank)
        initial, final = [row for row in record.decisions if not row.shadow_mode]
        selected = record.candidates[winner]
        assert initial.selected_candidate_id == final.selected_candidate_id == selected.candidate_id
        assert f"live_{result['post_processing']['decision']}" in {item.code for item in final.findings}
        shadow = [row for row in record.decisions if row.shadow_mode]
        if mode == "shadow":
            (check,) = shadow
            assert check.selected_candidate_id == record.candidates[1].candidate_id
            if directory == ROOT:
                assert winner == 0 and "live_ineligible" in {item.code for item in check.findings}
        else:
            assert not shadow
        # Join labels to the runtime IDs only after capture. Native file and
        # public representation can differ, so verify against the saved bytes.
        raw = (manifest.parent / selected.structure_artifact.uri).read_bytes()
        for label in (True, False):
            reference = OfflineReference(
                system_id=record.system_id,
                candidate_id=selected.candidate_id,
                structure_hash=selected.structure_hash,
                reference_label=label,
            )
            assert reference.label_for(record, final.selected_candidate_id, raw) is label


def test_capture_reader_label_isolation_uses_fresh_capture_ids(tmp_path, replay_case):
    _, _, identity, run = replay_case
    # Only the offline sidecar changes between repetitions. The core never
    # receives this file or any label. IDs are assigned by each new capture.
    sidecar = tmp_path / "offline-label.json"
    public = []
    decisions = []
    ids = []
    for mode, label in (("first", True), ("second", False)):
        sidecar.write_text(json.dumps({"reference_label": label}))
        public.append(run(mode))
        (manifest,) = (tmp_path / mode).glob("*/manifest.json")
        record = load_verified_record(manifest.parent, verify_manifest=True)
        live = record.decisions[-1]
        assert not live.shadow_mode
        winner = next(c for c in record.candidates if c.candidate_id == live.selected_candidate_id)
        decisions.append(
            (winner.structure_hash, live.policy_fingerprint, live.outcome, [f.code for f in live.findings])
        )
        complete = record.candidates[1]
        ids.append(complete.candidate_id)
        reference = OfflineReference(
            system_id=record.system_id,
            candidate_id=complete.candidate_id,
            structure_hash=complete.structure_hash,
            **json.loads(sidecar.read_bytes()),
        )
        unscoped = read_offline_capture(manifest.parent, (reference,))
        assert unscoped.candidates[1].reasons == ("missing_request",)
        assert unscoped.candidates[1].reference_label is None
        evaluated = read_offline_capture(manifest.parent, (reference,), request={**identity, "assembly_identity": "A"})
        assert evaluated.record == record
        incomplete, joined = evaluated.candidates
        assert "missing_ligand" in incomplete.reasons
        assert joined.candidate_id == complete.candidate_id and not joined.reasons
        assert joined.reference_label is label
    assert ids[0] != ids[1]
    assert public[0] == public[1]
    assert decisions[0] == decisions[1]


def test_worker_capture_replays_same_bank_across_offline_labels(tmp_path, replay_case):
    _, _, identity, run = replay_case
    run("capture")
    (manifest,) = (tmp_path / "capture").glob("*/manifest.json")
    directory = manifest.parent
    request = {**identity, "assembly_identity": "A"}
    evaluations = {}
    for name, label in (("comparison-a", True), ("comparison-b", False)):
        record = load_verified_record(directory, verify_manifest=True)
        references = tuple(
            OfflineReference(
                system_id=record.system_id,
                candidate_id=candidate.candidate_id,
                structure_hash=candidate.structure_hash,
                reference_label=label,
            )
            for candidate in record.candidates
        )
        evaluations[name] = read_offline_capture(directory, references, request=request)

    reconcile_offline_comparisons(evaluations)
    first, second = evaluations.values()
    assert {row.attempt_id: row.status for row in first.attempts} == {
        row.attempt_id: row.status for row in second.attempts
    }
    assert {row.candidate_id for row in first.candidates} == {row.candidate_id for row in second.candidates}
    assert {row.candidate_id: row.structure_hash for row in first.candidates} == {
        row.candidate_id: row.structure_hash for row in second.candidates
    }
    assert {row.reference_label for row in first.candidates if row.reference_label is not None} == {True}
    assert {row.reference_label for row in second.candidates if row.reference_label is not None} == {False}
    assert [row.reference_label is None for row in first.candidates] == [
        row.reference_label is None for row in second.candidates
    ]
