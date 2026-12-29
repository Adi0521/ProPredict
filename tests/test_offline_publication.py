"""The evaluator must distinguish a finished capture from a diagnostic snapshot."""

import json
from pathlib import Path

import pytest

import config
from benchmarks.candidate_replay import load_verified_record
from benchmarks.offline_reader import read_offline_capture
from orchestrator import capture


@pytest.fixture
def published(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CANDIDATE_CAPTURE_ENABLED", True)
    monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", True)
    monkeypatch.setattr(config, "CANDIDATE_CAPTURE_DIR", str(tmp_path))
    recorder = capture.start_capture("fixture-run", "fixture-input")
    capture.finish_capture(recorder, "failed")
    directory = recorder.store.directory
    record = load_verified_record(directory, verify_manifest=True)
    assert [decision.shadow_mode for decision in record.decisions] == [False, True]
    return directory


@pytest.mark.parametrize(
    "key,value",
    [
        ("status", "running"),
        ("schema_version", "0.9.0"),
        ("contract_sha256", None),
        ("run_id", "another-run"),
        ("system_id", "another-system"),
        ("decision_count", 2),
        ("shadow_decision_count", 0),
        ("attempt_count", 1),
        ("candidate_count", False),
        ("recording_errors", 1),
    ],
)
def test_publication_fields_must_agree(published, key, value):
    path = published / "manifest.json"
    data = json.loads(path.read_bytes())
    if value is None:
        del data[key]
    else:
        data[key] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="manifest"):
        load_verified_record(published, verify_manifest=True)


def test_missing_manifest_cannot_turn_a_capture_into_a_fixture(published):
    (published / "manifest.json").unlink()
    (published / "request.json").write_text("{}")
    assert load_verified_record(published).run_id == "fixture-run"
    with pytest.raises(ValueError, match="Missing capture manifest"):
        load_verified_record(published, verify_manifest=True)


def test_valid_json_edit_breaks_publication_digest(published):
    path = published / "contract.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="contract_sha256"):
        load_verified_record(published, verify_manifest=True)


def test_failed_run_and_cache_hit_have_distinct_reasons(published):
    assert read_offline_capture(published).unresolved_reason == "no_outputs"
    recorder = capture.start_capture("reused", "fixture-input")
    capture.finish_capture(recorder, "cache_hit")
    result = read_offline_capture(recorder.store.directory)
    assert result.unresolved_reason == "cache_hit"
    assert result.attempts == result.candidates == ()


@pytest.mark.parametrize("name", ["contract.json", "manifest.json"])
def test_publication_metadata_cannot_escape_root(published: Path, name):
    path = published / name
    outside = path.rename(published.parent / name)
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="within"):
        load_verified_record(published, verify_manifest=True)
