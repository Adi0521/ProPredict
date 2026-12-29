"""Offline worker storage checks. No Docker daemon, Modal account or model calls."""

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

import config
from benchmarks.candidate_replay import load_verified_record
from orchestrator import tasks

ROOT = Path(__file__).resolve().parents[1]
MOUNT = "/var/lib/propredict/captures"


def test_compose_mount_is_private_to_worker():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    assert "candidate_captures" in compose["volumes"]
    worker = compose["services"]["celery_worker"]
    assert f"candidate_captures:{MOUNT}" in worker["volumes"]
    assert f"CANDIDATE_CAPTURE_DIR={MOUNT}" in worker["environment"]
    for flag in ("CANDIDATE_CAPTURE_ENABLED", "CANDIDATE_SHADOW_ENABLED"):
        assert f"{flag}=${{{flag}:-False}}" in worker["environment"]
    for name, service in compose["services"].items():
        if name != "celery_worker":
            assert all("candidate_captures" not in volume for volume in service.get("volumes", []))


@pytest.mark.parametrize("mounted", [False, True])
def test_mounted_worker_settings_take_precedence_over_dotenv(monkeypatch, mounted):
    worker_env = {
        "CANDIDATE_CAPTURE_DIR": MOUNT,
        "CANDIDATE_CAPTURE_ENABLED": "True",
        "CANDIDATE_SHADOW_ENABLED": "True",
    }
    for key, value in worker_env.items():
        if mounted:
            monkeypatch.setenv(key, value)
        else:
            monkeypatch.delenv(key, raising=False)

    def load_dotenv(override):
        assert override
        monkeypatch.setenv("CANDIDATE_CAPTURE_DIR", "./captures")
        monkeypatch.setenv("CANDIDATE_CAPTURE_ENABLED", "False")
        monkeypatch.setenv("CANDIDATE_SHADOW_ENABLED", "False")

    monkeypatch.setattr("dotenv.load_dotenv", load_dotenv)
    settings = runpy.run_path(config.__file__)
    assert settings["CANDIDATE_CAPTURE_DIR"] == (MOUNT if mounted else "./captures")
    assert settings["CANDIDATE_CAPTURE_ENABLED"] is mounted
    assert settings["CANDIDATE_SHADOW_ENABLED"] is mounted


@pytest.fixture
def modal_worker(monkeypatch, tmp_path):
    # Evaluate the real decorators with local stand-ins for the optional SDK.
    sdk = Mock()
    functions = {}

    def register(**options):
        def decorate(function):
            functions[function.__name__] = options
            return function

        return decorate

    sdk.App.return_value.function.side_effect = register
    sdk.asgi_app.return_value = lambda function: function
    sdk.Dict.from_name.return_value = {}
    monkeypatch.setitem(sys.modules, "modal", sdk)
    module = runpy.run_path(str(ROOT / "modal_app.py"))
    volume = sdk.Volume.from_name.return_value
    sdk.Volume.from_name.assert_called_once_with("propredict-candidate-captures", create_if_missing=True)
    sdk.Secret.from_dict.assert_called_once_with({"CANDIDATE_CAPTURE_DIR": MOUNT})
    worker = functions.pop("run_prediction")
    assert worker["volumes"] == {MOUNT: volume}
    assert worker["secrets"] == [sdk.Secret.from_name.return_value, sdk.Secret.from_dict.return_value]
    assert all("volumes" not in options for options in functions.values())
    monkeypatch.setattr(config, "CANDIDATE_CAPTURE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", False)
    return module["run_prediction"], volume, sdk.Dict.from_name.return_value


@pytest.mark.parametrize("enabled", [False, True])
def test_modal_commits_after_finalization_only_when_enabled(modal_worker, tmp_path, monkeypatch, enabled):
    run, volume, _ = modal_worker
    monkeypatch.setattr(config, "CANDIDATE_CAPTURE_ENABLED", enabled)
    cached = {"status": "completed", "run_id": "previous"}
    redis = Mock()
    redis.get.return_value = json.dumps(cached)
    monkeypatch.setattr(tasks, "_get_redis", lambda: redis)
    published = []

    def commit():
        (manifest,) = tmp_path.glob("*/manifest.json")
        published.append((json.loads(manifest.read_text()), load_verified_record(manifest.parent)))

    volume.commit.side_effect = commit
    assert run({"run_id": "current", "sequence": "A"}) == cached
    if enabled:
        volume.commit.assert_called_once_with()
        ((state, record),) = published
        assert state["status"] == "complete" and state["run_outcome"] == "cache_hit"
        assert record.run_id == "current"
    else:
        volume.commit.assert_not_called()
        assert not list(tmp_path.glob("*/manifest.json"))


@pytest.mark.parametrize("failure", [False, True])
def test_modal_commit_error_preserves_result_exception_and_progress_cleanup(modal_worker, monkeypatch, caplog, failure):
    run, volume, progress = modal_worker
    monkeypatch.setattr(config, "CANDIDATE_CAPTURE_ENABLED", True)
    volume.commit.side_effect = OSError("private details")
    result = {"status": "completed"}

    def predict(request, progress_cb):
        progress_cb(90, "finalizing")
        assert progress[request["run_id"]]["progress_percent"] == 90
        if failure:
            raise RuntimeError("original failure")
        return result

    monkeypatch.setattr(tasks, "_run_prediction_core", predict)
    if failure:
        with pytest.raises(RuntimeError, match="original failure"):
            run({"run_id": "job"})
    else:
        assert run({"run_id": "job"}) is result
    volume.commit.assert_called_once_with()
    assert progress == {}
    assert "volume commit failed (OSError)" in caplog.text
    assert "private details" not in caplog.text
