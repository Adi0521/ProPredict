"""Run-scoped capture lifecycle, without external services."""

import json
import runpy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import pytest

import config
from models.schemas import StructurePrediction
from orchestrator import capture, scoring, tasks


@pytest.fixture
def root(tmp_path, monkeypatch):
    directory = tmp_path / "captures"
    monkeypatch.setattr(config, "CANDIDATE_CAPTURE_DIR", str(directory))
    monkeypatch.setattr(config, "CANDIDATE_CAPTURE_ENABLED", True)
    monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", False)
    return directory


@pytest.fixture
def cache(monkeypatch):
    redis = Mock()
    redis.get.return_value = None
    monkeypatch.setattr(tasks, "_get_redis", lambda: redis)
    for flag in ("AGENT_ENABLED", "BOLTZ_ENABLED", "OPENFOLD_ENABLED", "ROSETTAFOLD_ENABLED"):
        monkeypatch.setattr(tasks, flag, False)
    monkeypatch.setattr(scoring, "count_clashes", lambda _: 0)
    monkeypatch.setattr(scoring, "PLDDT_ACCEPT_THRESHOLD", 75)
    monkeypatch.setattr(
        tasks,
        "call_esmfold_api",
        Mock(
            return_value=StructurePrediction(
                structure_pdb="fixture",
                plddt_scores=[90],
                mean_plddt=90,
                seed=0,
            )
        ),
    )
    return redis


def manifest(root):
    (path,) = root.glob("*/manifest.json")
    data = json.loads(path.read_text())
    assert path.parent.name == str(UUID(data["capture_id"]))
    assert not (path.parent / "contract.json").exists()
    return data


@pytest.mark.parametrize("enabled,shadow", [(None, None), ("False", "True"), ("True", "True")])
def test_flags(monkeypatch, enabled, shadow):
    monkeypatch.setattr("dotenv.load_dotenv", lambda **kwargs: None)
    for key, value in [("CANDIDATE_CAPTURE_ENABLED", enabled), ("CANDIDATE_SHADOW_ENABLED", shadow)]:
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    values = runpy.run_path(config.__file__)
    assert values["CANDIDATE_CAPTURE_ENABLED"] is (enabled == "True")
    assert values["CANDIDATE_SHADOW_ENABLED"] is (enabled == shadow == "True")


def test_disabled_and_enabled_have_same_response_and_progress(root, cache, monkeypatch):
    request = {"run_id": "demo", "sequence": "A", "webhook_url": "https://secret.invalid/private"}

    def run(enabled):
        monkeypatch.setattr(config, "CANDIDATE_CAPTURE_ENABLED", enabled)
        events = []
        result = tasks._run_prediction_core(request, lambda *event: events.append(event))
        assert result.pop("created_at") and result.pop("completed_at")
        return result, events

    baseline = run(False)
    assert baseline[0]["status"] == "completed"
    assert not root.exists()
    monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", True)
    assert run(True) == baseline
    data = manifest(root)
    assert data["shadow_requested"] is True
    assert data["run_outcome"] == "completed"
    assert data["status"] == "incomplete"
    assert "secret.invalid" not in json.dumps(data)


def test_cache_hit_records_current_request_and_preserves_cached_result(root, cache):
    cached = {"status": "completed", "run_id": "previous"}

    def lookup(key):
        assert manifest(root)["status"] == "running"
        return json.dumps(cached)

    cache.get.side_effect = lookup
    assert tasks._run_prediction_core({"run_id": "current", "sequence": "A"}) == cached
    tasks.call_esmfold_api.assert_not_called()
    assert manifest(root)["run_id"] == "current"
    assert manifest(root)["run_outcome"] == "cache_hit"


def test_backend_failure_finalizes_without_copying_exception(root, cache):
    tasks.call_esmfold_api.side_effect = RuntimeError("private backend details")
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["status"] == "failed"
    data = manifest(root)
    assert data["run_outcome"] == "failed"
    assert data["run_id"] == result["run_id"]
    assert "private backend details" not in json.dumps(data)


def test_interruption_is_propagated(root, cache):
    tasks.call_esmfold_api.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        tasks._run_prediction_core({"sequence": "A"})
    assert manifest(root)["run_outcome"] == "interrupted"


def test_concurrent_reused_run_id_isolated(root):
    def execute(index):
        recorder = capture.start_capture("../../same")
        assert recorder is not None
        outcome = "completed" if index % 2 else "failed"
        capture.finish_capture(recorder, outcome)
        return str(recorder.capture_id), outcome

    with ThreadPoolExecutor(max_workers=4) as pool:
        expected = dict(pool.map(execute, range(12)))
    actual = {p.parent.name: json.loads(p.read_text())["run_outcome"] for p in root.glob("*/manifest.json")}
    assert len(actual) == 12
    assert actual == expected


def test_storage_unavailable_keeps_prediction(root, cache, caplog):
    root.write_text("not a directory")
    assert tasks._run_prediction_core({"sequence": "A"})["status"] == "completed"
    assert "capture initialization failed" in caplog.text


def test_failed_final_write_keeps_original_manifest_and_response(root, cache, monkeypatch, caplog):
    replace = Path.replace

    def fail_on_final_write(self, target):
        if target.exists():
            raise OSError("sensitive path")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_on_final_write)
    assert tasks._run_prediction_core({"sequence": "A"})["status"] == "completed"
    assert manifest(root)["status"] == "running"
    assert "finalization failed" in caplog.text
    assert "sensitive path" not in caplog.text
