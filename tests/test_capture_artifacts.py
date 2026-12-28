"""Offline checks of native file retention and failure isolation."""

import io
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

import config
from models.candidate_contract import Attempt
from orchestrator import capture
from orchestrator.backends import boltz, esmfold
from orchestrator.capture_store import ArtifactEntry

RECORDED = Path(__file__).parent / "fixtures" / "candidate_contract" / "recorded"
REQUEST = json.loads((RECORDED / "request.json").read_bytes())


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CANDIDATE_CAPTURE_ENABLED", True)
    monkeypatch.setattr(config, "CANDIDATE_CAPTURE_DIR", str(tmp_path))
    run = capture.start_capture("artifact-test", REQUEST["sequence_identity"])
    assert run is not None
    token = capture.active_capture.set(run)
    try:
        yield run
    finally:
        capture.active_capture.reset(token)
        capture.finish_capture(run, "completed")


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
    assert run_boltz() == run_boltz() == baseline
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


@pytest.mark.parametrize("failure", ["timeout", "nonzero", "parse"])
def test_partial_output_keeps_original_failure(recorder, monkeypatch, failure):
    def run(cmd, **kwargs):
        fake_outputs(cmd, {"input_model_0.cif": b"partial"})
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, 1)
        return subprocess.CompletedProcess(cmd, int(failure == "nonzero"), stderr="diagnostic")

    monkeypatch.setattr(boltz.subprocess, "run", run)
    monkeypatch.setattr(boltz, "_cif_to_pdb", Mock(side_effect=ValueError("bad file")))
    error = {"timeout": subprocess.TimeoutExpired, "nonzero": RuntimeError, "parse": ValueError}[failure]
    with pytest.raises(error):
        run_boltz()
    (attempt,) = rows(recorder, "attempts.jsonl", Attempt)
    (entry,) = files(recorder)
    assert attempt.status == "partial"
    assert attempt.failure_reason == error.__name__
    assert entry.attempt_id == attempt.attempt_id
    assert capture.active_attempt.get() is None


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


def test_local_pdb_embedded_confidence_shares_storage(recorder):
    raw = (RECORDED / "esmfold.pdb").read_bytes()

    @capture.record_backend("test")
    def local(seed=0):
        esmfold._capture_pdb(raw.decode(), True)

    local()
    structure, confidence = files(recorder)
    assert structure.artifact.uri == confidence.artifact.uri
    assert (recorder.store.directory / structure.artifact.uri).read_bytes() == raw
    assert (structure.artifact.units, confidence.artifact.units) == ("angstrom", "fraction")
