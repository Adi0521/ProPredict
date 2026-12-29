"""Offline checks of native file retention and failure isolation."""

import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

import config
from benchmarks.candidate_replay import load_verified_record
from models.candidate_contract import Attempt, Candidate
from models.schemas import PostProcessingResult, StructurePrediction
from orchestrator import capture
from orchestrator.backends import boltz, esmfold
from orchestrator.capture_store import ArtifactEntry

RECORDED = Path(__file__).parent / "fixtures" / "candidate_contract" / "recorded"
REQUEST = json.loads((RECORDED / "request.json").read_bytes())


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CANDIDATE_CAPTURE_ENABLED", True)
    monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", False)
    monkeypatch.setattr(config, "CANDIDATE_CAPTURE_DIR", str(tmp_path))
    run = capture.start_capture("artifact-test", REQUEST["sequence_identity"])
    assert run is not None
    token = capture.active_capture.set(run)
    try:
        yield run
    finally:
        capture.active_capture.reset(token)


def rows(run, name, model):
    path = run.store.directory / name
    return [model.model_validate_json(line) for line in path.read_text().splitlines()]


def files(run):
    entries = rows(run, "artifacts.jsonl", ArtifactEntry)
    for entry in entries:
        entry.artifact.verify_bytes((run.store.directory / entry.artifact.uri).read_bytes())
    return entries


def run_boltz():
    return boltz.call_boltz(REQUEST["sequence_identity"], context={"ligands": [{"smiles": REQUEST["ligand_identity"]}]})


@pytest.fixture
def native_files():
    return {p.name: p.read_bytes() for p in RECORDED.glob("*input_model_0.*")}


def fake_outputs(cmd, outputs):
    path = Path(cmd[cmd.index("--out_dir") + 1]) / "boltz_results_input" / "predictions" / "input"
    path.mkdir(parents=True)
    for name, content in outputs.items():
        (path / name).write_bytes(content)
    return path


def test_every_rank_survives_cleanup_and_duplicate_content(recorder, monkeypatch, native_files):
    assert len(native_files) == 5
    outputs = dict(native_files)
    outputs.update({name.replace("model_0", "model_1"): value for name, value in native_files.items()})
    outputs["affinity_input.json"] = b"{}"
    locations = []

    def run(cmd, **kwargs):
        path = fake_outputs(cmd, outputs)
        locations.append(path)
        (path / "unrelated.json").write_text("ignore")
        (path / "input_model_2.cif").symlink_to(path / "input_model_0.cif")
        return subprocess.CompletedProcess(cmd, 0, stderr="")

    monkeypatch.setattr(boltz.subprocess, "run", run)
    # Exercise the unchanged public conversion as well as capture of the native CIF.
    token = capture.active_capture.set(None)
    try:
        baseline = run_boltz()
    finally:
        capture.active_capture.reset(token)
    assert not (recorder.store.directory / "artifacts").exists()
    first = run_boltz()
    second = run_boltz()
    assert first == second == baseline
    assert all(not p.exists() for p in locations)
    attempts = rows(recorder, "attempts.jsonl", Attempt)
    assert len({a.attempt_id for a in attempts}) == 2
    refs = files(recorder)
    assert len(refs) == 22
    for attempt in attempts:
        owned = [entry for entry in refs if entry.attempt_id == attempt.attempt_id]
        assert {entry.source_name for entry in owned} == set(outputs)
        for entry in owned:
            assert entry.output_rank == (1 if "model_1" in entry.source_name else 0)
            assert (recorder.store.directory / entry.artifact.uri).read_bytes() == outputs[entry.source_name]
    assert len(list((recorder.store.directory / "artifacts").iterdir())) == 6
    assert recorder.recording_errors == 0

    snapshot = recorder.snapshot()
    assert rows(recorder, "candidates.jsonl", Candidate) == list(snapshot.candidates)
    assert len({c.candidate_id for c in snapshot.candidates}) == 4
    assert len({c.structure_hash for c in snapshot.candidates}) == 1
    assert len(snapshot.eligible_candidates(**REQUEST)) == 4
    for attempt in attempts:
        ranked = {c.output_rank: c for c in snapshot.candidates if c.attempt_id == attempt.attempt_id}
        assert set(ranked) == {0, 1}
        assert all(c.parent_candidate_id is None for c in ranked.values())
        assert any(ref.artifact_type == "affinity" for ref in ranked[0].confidence_artifacts)
        assert all(ref.artifact_type != "affinity" for ref in ranked[1].confidence_artifacts)
    for prediction, attempt in zip((first, second), attempts, strict=True):
        capture.note_selection(prediction)
        assert recorder.current.attempt_id == attempt.attempt_id
        assert recorder.current.output_rank == 0
    recorder.record_decision(
        "final", "Fixture selection.", PostProcessingResult(num_clashes=0, score=70, decision="accept")
    )
    snapshot = recorder.snapshot()
    (decision,) = snapshot.decisions
    assert decision.considered_candidate_ids == tuple(c.candidate_id for c in snapshot.candidates if c.output_rank == 0)
    assert decision.selected_candidate_id == recorder.current.candidate_id
    capture.finish_capture(recorder, "completed")
    published = load_verified_record(recorder.store.directory)
    assert published.attempts == snapshot.attempts
    assert published.candidates == snapshot.candidates
    assert published.decisions == snapshot.decisions


def test_changed_confidence_prevents_publication(recorder, monkeypatch, native_files):
    def run(cmd, **kwargs):
        fake_outputs(cmd, native_files)
        return subprocess.CompletedProcess(cmd, 0, stderr="")

    monkeypatch.setattr(boltz.subprocess, "run", run)
    prediction = run_boltz()
    capture.note_selection(prediction)
    recorder.record_decision(
        "final", "Fixture selection.", PostProcessingResult(num_clashes=0, score=70, decision="accept")
    )
    directory = recorder.store.directory
    (directory / recorder.current.confidence_artifacts[0].uri).write_bytes(b"changed")
    capture.finish_capture(recorder, "completed")
    assert json.loads((directory / "manifest.json").read_bytes())["reason"] == "publication_failed"
    assert not (directory / "contract.json").exists()


@pytest.mark.parametrize("failure", ["timeout", "nonzero", "parse"])
def test_partial_output_keeps_original_failure(recorder, monkeypatch, failure):
    def run(cmd, **kwargs):
        fake_outputs(cmd, {"input_model_0.cif": b"partial"})
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, 1)
        return subprocess.CompletedProcess(cmd, int(failure == "nonzero"), stderr="diagnostic")

    monkeypatch.setattr(boltz.subprocess, "run", run)
    monkeypatch.setattr(boltz, "_cif_to_pdb", Mock(side_effect=ValueError("bad file")))
    monkeypatch.setattr(boltz, "get_boltz_build_info", lambda: {"label": "fixture-build"})
    error = {"timeout": subprocess.TimeoutExpired, "nonzero": RuntimeError, "parse": ValueError}[failure]
    with pytest.raises(error):
        run_boltz()
    (attempt,) = rows(recorder, "attempts.jsonl", Attempt)
    (entry,) = files(recorder)
    assert attempt.status == "partial"
    assert attempt.backend_version == "fixture-build"
    assert attempt.failure_reason == error.__name__
    assert entry.attempt_id == attempt.attempt_id
    assert capture.active_attempt.get() is None
    assert len(recorder.snapshot().matching_candidates(**REQUEST)) == 1
    assert recorder.snapshot().eligible_candidates(**REQUEST) == ()
    capture.finish_capture(recorder, "failed")
    published = load_verified_record(recorder.store.directory)
    assert published.attempts == (attempt,)
    assert len(published.matching_candidates(**REQUEST)) == 1
    assert published.eligible_candidates(**REQUEST) == ()


def test_missing_partial_build_does_not_mask_error_or_drop_attempt(recorder, monkeypatch, caplog):
    def run(cmd, **kwargs):
        fake_outputs(cmd, {"input_model_0.cif": b"partial"})
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(boltz.subprocess, "run", run)
    monkeypatch.setattr(boltz, "get_boltz_build_info", Mock(side_effect=OSError("private detail")))
    with pytest.raises(subprocess.TimeoutExpired):
        run_boltz()
    (attempt,) = recorder.snapshot().attempts
    assert attempt.status == "partial" and attempt.backend_version is None
    assert attempt.failure_reason == "TimeoutExpired"
    assert "private detail" not in caplog.text


def test_artifact_failure_does_not_drop_siblings_or_change_response(recorder, monkeypatch, native_files):
    original = recorder.store.preserve

    def broken(source, **kwargs):
        if kwargs["kind"] == "pae":
            raise OSError("unavailable")
        return original(source, **kwargs)

    def run(cmd, **kwargs):
        fake_outputs(cmd, native_files)
        return subprocess.CompletedProcess(cmd, 0, stderr="")

    monkeypatch.setattr(boltz.subprocess, "run", run)
    monkeypatch.setattr(recorder.store, "preserve", broken)
    pdb = boltz._cif_to_pdb(str(RECORDED / "input_model_0.cif"))
    assert run_boltz().structure_pdb == pdb
    assert recorder.recording_errors == 1
    assert {e.artifact.artifact_type for e in files(recorder)} == {"structure", "plddt", "pde", "confidence_summary"}
    assert rows(recorder, "attempts.jsonl", Attempt)[0].status == "succeeded"


def test_corrupt_duplicate_is_detected(recorder):
    def save():
        return recorder.store.preserve(io.BytesIO(b"original"), kind="structure", extension="cif", units="angstrom")

    ref = save()
    (recorder.store.directory / ref.uri).write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        save()
    assert not list((recorder.store.directory / "artifacts").glob("*.tmp"))


def test_local_partial_output_records_configured_checkpoint(recorder, monkeypatch):
    model = Mock()
    model.parameters.return_value = iter([Mock(device="cpu")])
    model.output_to_pdb.return_value = ["ATOM      1  N   MET A   1\n"]
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    monkeypatch.setattr(esmfold, "ESMFOLD_MODEL_NAME", "fixture-checkpoint")
    monkeypatch.setattr(esmfold, "_get_esmfold_local", lambda: (model, Mock(return_value={})))
    with pytest.raises(ValueError, match="No CA atoms"):
        esmfold.call_esmfold_local("fixture")
    (attempt,) = recorder.snapshot().attempts
    assert attempt.status == "partial" and attempt.backend_version == "fixture-checkpoint"
    assert recorder.candidates[0].confidence_artifacts == ()


def test_local_pdb_embedded_confidence_shares_storage(recorder):
    raw = (RECORDED / "esmfold.pdb").read_bytes()

    @capture.record_backend("test")
    def local(sequence, seed=0):
        esmfold._capture_pdb(raw.decode(), True)

    local(REQUEST["sequence_identity"])
    structure, confidence = files(recorder)
    assert structure.artifact.uri == confidence.artifact.uri
    assert (recorder.store.directory / structure.artifact.uri).read_bytes() == raw
    assert (structure.artifact.units, confidence.artifact.units) == ("angstrom", "fraction")
    assert recorder.snapshot().eligible_candidates(**REQUEST) == ()
    assert recorder.candidates[0].ligand_identity is None


@capture.record_backend("fixture")
def _recorded_prediction(sequence, seed=0):
    text = (RECORDED / "esmfold.pdb").read_text()
    esmfold._capture_pdb(text, True)
    return StructurePrediction(structure_pdb=text, seed=seed, mean_plddt=70, plddt_scores=[70])


def test_agent_relaxations_follow_current_candidate_without_inheriting_scores(recorder, monkeypatch):
    from orchestrator import agent

    prediction = _recorded_prediction(REQUEST["sequence_identity"])
    capture.note_selection(prediction)
    state = {"current_pdb": prediction.structure_pdb}
    monkeypatch.setattr(agent, "ROSETTA_ENABLED", True)
    monkeypatch.setattr(agent, "count_clashes", lambda _: 0)
    monkeypatch.setattr(agent, "run_rosetta_relax", lambda pdb: (pdb + "REMARK transformed\n", -1.0))
    for _ in range(2):
        response = json.loads(agent._execute_agent_tool("run_rosetta_relax", {}, state))
        assert response["status"] == "completed"
    original, child, latest = recorder.snapshot().candidates
    assert recorder.current == latest
    assert child.parent_candidate_id == original.candidate_id
    assert latest.parent_candidate_id == child.candidate_id
    assert original.confidence_artifacts
    assert child.confidence_artifacts == latest.confidence_artifacts == ()
    assert len({c.structure_hash for c in (original, child, latest)}) == 3
    latest.structure_artifact.verify_bytes(state["current_pdb"].encode())


def test_unadopted_child_does_not_change_parent(recorder):
    prediction = _recorded_prediction(REQUEST["sequence_identity"])
    capture.note_selection(prediction)
    original = recorder.current
    for _ in range(2):
        _, _, child = capture.capture_relaxation(lambda text: (text, -1.0), prediction.structure_pdb)
        assert child.parent_candidate_id == original.candidate_id
        assert child.structure_hash == original.structure_hash
        assert recorder.current == original
    assert len({c.candidate_id for c in recorder.snapshot().candidates}) == 3


def test_orphan_transform_preserved_without_inventing_parent(recorder):
    prediction = _recorded_prediction(REQUEST["sequence_identity"])
    capture.note_selection(prediction)
    assert capture.capture_relaxation(lambda text: ("result", 0), "unrelated input") == ("result", 0, None)
    assert len(recorder.candidates) == 1
    assert recorder.recording_errors == 1
    assert files(recorder)[-1].source_name == "relaxed.pdb"


def test_failed_transform_preserves_parent_and_error(recorder):
    prediction = _recorded_prediction(REQUEST["sequence_identity"])
    capture.note_selection(prediction)
    with pytest.raises(RuntimeError, match="original error"):
        capture.capture_relaxation(Mock(side_effect=RuntimeError("original error")), prediction.structure_pdb)
    assert recorder.snapshot().attempts[-1].status == "failed"
    assert recorder.snapshot().candidates == (recorder.current,)


def test_fresh_invocation_uses_its_own_declared_identities(recorder, monkeypatch, native_files):
    def run(cmd, **kwargs):
        fake_outputs(cmd, native_files)
        return subprocess.CompletedProcess(cmd, 0, stderr="")

    monkeypatch.setattr(boltz.subprocess, "run", run)
    original = _recorded_prediction("first-input")
    capture.note_selection(original)
    new = boltz.call_boltz(sequence="new-input", context={"protein_copies": 2})
    capture.note_selection(new)
    first, second = recorder.snapshot().candidates
    assert (first.sequence_identity, first.assembly_identity) == ("first-input", "A")
    assert (second.sequence_identity, second.assembly_identity) == ("new-input", "A,B")
    assert second.parent_candidate_id is None
    assert recorder.current == second
