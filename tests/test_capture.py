"""Run-scoped capture lifecycle, without external services."""

import io
import json
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

import config
from benchmarks.candidate_replay import load_verified_record
from models.candidate_contract import Decision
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
    if data["status"] == "incomplete":
        assert not (path.parent / "contract.json").exists()
        assert "contract_sha256" not in data
    return data


def replay(root):
    data = manifest(root)
    assert data["status"] == "complete"
    directory = root / data["capture_id"]
    assert sha256((directory / "contract.json").read_bytes()).hexdigest() == data["contract_sha256"]
    record = load_verified_record(directory)
    assert record.schema_version == data["schema_version"]
    assert (record.run_id, record.system_id) == (data["run_id"], data["system_id"])
    assert len(record.attempts) == data["attempt_count"]
    assert len(record.candidates) == data["candidate_count"]
    assert len(record.decisions) == data["decision_count"] + data["shadow_decision_count"]
    return record


def decisions(root):
    (path,) = root.glob("*/decisions.jsonl")
    rows = [Decision.model_validate_json(line) for line in path.read_text().splitlines()]
    assert len(rows) == manifest(root)["decision_count"]
    return rows


def shadow_decision(root):
    data = manifest(root)
    assert data["shadow_status"] == "recorded"
    assert data["shadow_decision_count"] == 1
    (path,) = root.glob("*/shadow_decisions.jsonl")
    row = Decision.model_validate_json(path.read_bytes())
    assert row.shadow_mode and row.outcome == "unresolved"
    return row


def codes(row):
    return {finding.code for finding in row.findings}


def skips(row):
    return {item.stage: item.reason_code for item in row.skipped_stages}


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
    assert data["reason"] == "untracked_selection"
    assert "secret.invalid" not in json.dumps(data)
    initial, final = decisions(root)
    assert "untracked_selection" in codes(initial)
    assert not initial.shadow_mode and not final.shadow_mode
    assert data["shadow_status"] == "incomplete_capture"


def test_cache_hit_records_current_request_and_preserves_cached_result(root, cache, monkeypatch):
    monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", True)
    cached = {"status": "completed", "run_id": "previous"}

    def lookup(key):
        assert manifest(root)["status"] == "running"
        assert not list(root.glob("*/contract.json"))
        return json.dumps(cached)

    cache.get.side_effect = lookup
    assert tasks._run_prediction_core({"run_id": "current", "sequence": "A"}) == cached
    tasks.call_esmfold_api.assert_not_called()
    data = manifest(root)
    assert data["run_id"] == "current"
    assert data["run_outcome"] == "cache_hit"
    assert data["cache_lookup"] == "hit"
    assert data["shadow_status"] == "skipped_cache_hit"
    assert not list(root.glob("*/shadow_decisions.jsonl"))
    assert data["cache_write"] == "not_attempted"
    assert data["cache_source"] == tasks.generate_cache_key("A", {}, "fast")
    assert data["cached_run_id"] == "previous"
    assert data["attempt_count"] == 0
    assert not list(root.glob("*/attempts.jsonl"))
    (row,) = decisions(root)
    assert row.policy_name == "runtime"
    assert row.selected_candidate_id is None and row.considered_candidate_ids == ()
    assert skips(row) == {"pipeline": "cache_hit"}
    record = replay(root)
    assert record.decisions == (row,) and record.attempts == record.candidates == ()


def test_backend_failure_finalizes_without_copying_exception(root, cache):
    tasks.call_esmfold_api.side_effect = RuntimeError("private backend details")
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["status"] == "failed"
    data = manifest(root)
    assert data["run_outcome"] == "failed"
    assert data["run_id"] == result["run_id"]
    assert "private backend details" not in json.dumps(data)
    (row,) = decisions(root)
    assert "failed" in codes(row) and row.selected_candidate_id is None
    assert "private backend details" not in row.model_dump_json()


def test_interruption_is_propagated(root, cache, monkeypatch):
    monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", True)
    tasks.call_esmfold_api.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        tasks._run_prediction_core({"sequence": "A"})
    assert manifest(root)["run_outcome"] == "interrupted"
    assert manifest(root)["reason"] == "interrupted"
    assert manifest(root)["shadow_status"] == "skipped_interrupted"
    (row,) = decisions(root)
    assert "interrupted" in codes(row)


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


def test_completed_without_final_decision_is_incomplete(root):
    recorder = capture.start_capture("missing-final")
    capture.finish_capture(recorder, "completed")
    data = manifest(root)
    assert data["status"] == "incomplete" and data["reason"] == "missing_final_decision"


def test_storage_unavailable_keeps_prediction(root, cache, caplog):
    root.write_text("not a directory")
    assert tasks._run_prediction_core({"sequence": "A"})["status"] == "completed"
    assert "capture initialization failed" in caplog.text


def test_failed_final_write_keeps_original_manifest_and_response(root, remote, monkeypatch, caplog):
    replace = Path.replace

    def fail_on_final_write(self, target):
        if target.exists():
            raise OSError("sensitive path")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_on_final_write)
    assert tasks._run_prediction_core({"sequence": "A"})["status"] == "completed"
    assert manifest(root)["status"] == "running"
    (contract,) = root.glob("*/contract.json")
    assert load_verified_record(contract.parent).decisions
    assert not list(root.glob("*/*.tmp"))
    assert "finalization failed" in caplog.text
    assert "sensitive path" not in caplog.text


@pytest.mark.parametrize("fault", ["missing", "corrupt", "linked", "contract", "changed", "rename"])
def test_publication_failure_leaves_only_journals_and_preserves_response(root, remote, monkeypatch, caplog, fault):
    publish = capture.CaptureStore.publish_contract
    replace = Path.replace

    def inject_fault(store, record):
        path = store.directory / record.candidates[0].structure_artifact.uri
        if fault == "missing":
            path.unlink()
        elif fault == "corrupt":
            path.write_bytes(b"private corruption")
        elif fault == "linked":
            # Even a link to the right bytes must not escape the capture.
            external = path.rename(root / "external.pdb")
            path.symlink_to(external)
        elif fault == "contract":
            monkeypatch.setattr(type(record), "model_dump_json", lambda _: '{"truncated":')
        elif fault == "changed":
            payload = record.model_dump(mode="json")
            payload["created_at"] = "2000-01-01T00:00:00Z"
            monkeypatch.setattr(type(record), "model_dump_json", lambda _: json.dumps(payload))
        return publish(store, record)

    def fail_rename(source, target):
        if target.name == "contract.json":
            assert not target.exists()
            assert manifest(root)["status"] == "running"
            if fault == "rename":
                raise OSError("private storage failure")
        return replace(source, target)

    monkeypatch.setattr(capture.CaptureStore, "publish_contract", inject_fault)
    monkeypatch.setattr(Path, "replace", fail_rename)
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["status"] == "completed"
    assert result["ensemble_result"]["structure_pdb"] == remote.return_value.text
    data = manifest(root)
    assert data["status"] == "incomplete" and data["reason"] == "publication_failed"
    assert data["run_outcome"] == "completed" and data["recording_errors"] == 1
    assert len(attempts(root)) == 1 and len(decisions(root)) == 2
    assert not list(root.glob("*/*.tmp"))
    assert "publication failed" in caplog.text and "private" not in caplog.text
    if fault == "rename":
        assert "publication failed (OSError)" in caplog.text


def attempts(root):
    from models.candidate_contract import Attempt

    (path,) = root.glob("*/attempts.jsonl")
    return [Attempt.model_validate_json(line) for line in path.read_text().splitlines()]


@pytest.fixture
def remote(cache, monkeypatch):
    from orchestrator.backends import esmfold

    monkeypatch.setattr(tasks, "call_esmfold_api", esmfold.call_esmfold_api)
    monkeypatch.setattr(esmfold, "ESMFOLD_LOCAL", False)
    monkeypatch.setattr(esmfold, "ESMFOLD_API_URL", "https://secret.invalid/key")
    monkeypatch.setattr(esmfold, "ESMFOLD_RETRIES", 2)
    monkeypatch.setattr(esmfold, "time", Mock())
    text = "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.90           C\n"
    post = Mock(return_value=Mock(text=text, content=text.replace("\n", "\r\n").encode()))
    monkeypatch.setattr(esmfold.requests, "post", post)
    return post


def test_remote_retry_counts_each_call_once(root, remote):
    import requests

    remote.side_effect = [requests.Timeout("private failure"), remote.return_value]
    result = tasks._run_prediction_core({"run_id": "job", "sequence": "A"})
    assert result["status"] == "completed"
    assert result["total_seeds_tried"] == 1
    first, second = attempts(root)
    assert first.status == "failed" and first.failure_reason == "Timeout"
    assert second.status == "succeeded"
    assert first.attempt_id != second.attempt_id
    assert first.seed == second.seed == 0
    assert first.config_fingerprint == second.config_fingerprint
    assert first.system_id == second.system_id == manifest(root)["system_id"]
    assert first.cost.wall_seconds >= 0 and second.cost.wall_seconds >= 0
    assert first.cost.gpu_seconds is None
    assert manifest(root)["attempt_count"] == remote.call_count == 2
    assert replay(root).attempts == (first, second)
    assert "attempt_failed" in codes(decisions(root)[0])
    assert capture.active_capture.get() is None
    for item in (first, second):
        assert "private failure" not in item.model_dump_json()
        assert "secret.invalid" not in item.model_dump_json()


def test_exhausted_retries_recorded_before_failure(root, remote, monkeypatch):
    import requests

    monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", True)
    remote.side_effect = requests.Timeout("timeout")
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["status"] == "failed"
    assert [a.status for a in attempts(root)] == ["failed", "failed"]
    record = replay(root)
    assert record.attempts == tuple(attempts(root)) and record.candidates == ()
    shadow = shadow_decision(root)
    assert shadow.considered_candidate_ids == () and shadow.selected_candidate_id is None
    assert manifest(root)["cache_write"] == "not_attempted"
    assert capture.active_capture.get() is None


def test_repeated_failed_invocations_keep_unique_ids(root, remote, monkeypatch):
    from orchestrator.backends import boltz

    monkeypatch.setattr(tasks, "BOLTZ_ENABLED", True)
    monkeypatch.setattr(tasks, "ENSEMBLE_NUM_SEEDS", 2)
    monkeypatch.setattr(tasks, "random", Mock(randint=Mock(return_value=13)))
    monkeypatch.setattr(boltz.subprocess, "run", Mock(side_effect=FileNotFoundError("private path")))
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["status"] == "completed"
    assert result["total_seeds_tried"] == 1
    first, second, third = attempts(root)
    assert first.backend == "esmfold_remote"
    assert second.backend == third.backend == "boltz2"
    assert second.attempt_id != third.attempt_id
    assert second.seed == third.seed == 13
    assert second.failure_reason == third.failure_reason == "FileNotFoundError"
    assert manifest(root)["attempt_count"] == 3


@pytest.mark.parametrize("lookup,write", [("miss", "stored"), ("error", "error")])
def test_cache_accounting_does_not_add_backend_attempts(root, cache, remote, lookup, write):
    if lookup == "error":
        cache.get.side_effect = OSError("redis unavailable")
        cache.setex.side_effect = OSError("redis unavailable")
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["status"] == "completed"
    data = manifest(root)
    assert data["cache_lookup"] == lookup
    assert data["cache_write"] == write
    assert data["attempt_count"] == len(attempts(root)) == 1


def test_attempt_write_failure_isolated(root, remote, monkeypatch, caplog):
    monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", True)
    monkeypatch.setattr(capture.CaptureStore, "append_attempt", Mock(side_effect=OSError("secret storage path")))
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["status"] == "completed"
    data = manifest(root)
    assert data["attempt_count"] == data["recording_errors"] == 1
    assert data["shadow_status"] == "incomplete_capture"
    assert data["shadow_decision_count"] == 0
    assert data["status"] == "incomplete" and data["reason"] == "recording_error"
    assert "attempt recording failed" in caplog.text
    assert "secret storage path" not in caplog.text


def test_capture_error_preserves_backend_exception_and_restores_context(root, remote, monkeypatch):
    remote.side_effect = RuntimeError("backend failed")
    monkeypatch.setattr(capture.CaptureStore, "append_attempt", Mock(side_effect=OSError("storage failed")))
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["status"] == "failed"
    assert result["error_message"] == "backend failed"
    assert manifest(root)["recording_errors"] == 1
    assert capture.active_capture.get() is None


def test_concurrent_prediction_attempts_do_not_cross_runs(root, remote):
    from threading import Barrier

    barrier = Barrier(2)

    def post(*args, **kwargs):
        barrier.wait(timeout=5)
        return remote.return_value

    remote.side_effect = post
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(tasks._run_prediction_core, [{"sequence": "A", "run_id": key} for key in ("a", "b")]))
    assert all(result["status"] == "completed" for result in results)
    files = list(root.glob("*/attempts.jsonl"))
    assert len(files) == 2
    for path in files:
        row = json.loads(path.read_text())
        state = json.loads(path.with_name("manifest.json").read_text())
        assert row["run_id"] == state["run_id"]
        assert state["attempt_count"] == 1
        assert state["status"] == "complete"
        record = load_verified_record(path.parent)
        assert record.run_id == row["run_id"]
        assert str(record.attempts[0].attempt_id) == row["attempt_id"]
    assert {json.loads(path.read_text())["run_id"] for path in files} == {"a", "b"}


def test_raw_remote_bytes_preserved_across_cache_miss(root, remote):
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["predictions"][0]["structure_pdb"] == remote.return_value.text
    (stored,) = root.glob("*/artifacts/*.pdb")
    assert stored.read_bytes() == remote.return_value.content
    assert manifest(root)["artifact_count"] == 2
    assert manifest(root)["recording_errors"] == 0


@pytest.mark.parametrize("adopted", [False, True])
def test_fixed_path_records_relaxation_even_if_rejected(root, remote, monkeypatch, adopted):
    from models.candidate_contract import Candidate

    monkeypatch.setattr(tasks, "ROSETTA_ENABLED", True)
    monkeypatch.setattr(tasks, "REFINEMENT_MAX_ITERATIONS", 1)
    monkeypatch.setattr(scoring, "PLDDT_ACCEPT_THRESHOLD", 95.0)
    initial = remote.return_value.text
    updated = initial.replace("0.90", "0.99" if adopted else "0.50")
    monkeypatch.setattr(tasks, "run_rosetta_relax", lambda _: (updated, -1.0))
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["ensemble_result"]["structure_pdb"] == (updated if adopted else initial)
    (path,) = root.glob("*/candidates.jsonl")
    original, child = [Candidate.model_validate_json(line) for line in path.read_text().splitlines()]
    assert child.parent_candidate_id == original.candidate_id
    assert replay(root).candidates == (original, child)
    assert child.attempt_id != original.attempt_id
    assert child.confidence_artifacts == ()
    child.structure_artifact.verify_bytes(updated.encode())
    assert manifest(root)["candidate_count"] == 2
    assert manifest(root)["recording_errors"] == 0
    first, reassessed, final = decisions(root)
    assert first.outcome == "additional_action"
    assert first.considered_candidate_ids == (original.candidate_id,)
    assert first.selected_candidate_id == original.candidate_id
    assert "refinement" in codes(reassessed)
    assert reassessed.considered_candidate_ids == (original.candidate_id, child.candidate_id)
    assert ("plateau" in codes(reassessed)) is (not adopted)
    expected = child.candidate_id if adopted else original.candidate_id
    assert reassessed.selected_candidate_id == final.selected_candidate_id == expected
    assert final.outcome == "unresolved"


def test_live_decisions_validate_and_distinguish_threshold_input_from_score(root, remote, monkeypatch):
    monkeypatch.setattr(scoring, "count_clashes", lambda _: 4)
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["post_processing"]["score"] == 70
    assert result["post_processing"]["decision"] == "accept"
    initial, final = decisions(root)
    snapshot = replay(root)
    assert snapshot.decisions == (initial, final)
    assert initial.selected_candidate_id == final.selected_candidate_id == snapshot.candidates[0].candidate_id
    assert initial.policy_name == final.policy_name == "legacy_fixed"
    assert initial.policy_fingerprint == final.policy_fingerprint
    assert initial.outcome == final.outcome == "unresolved"
    assert {"initial", "live_accept", "threshold_input"} <= codes(initial)
    assert "mean pLDDT 90.0, accept threshold 75" in initial.model_dump_json()
    assert skips(initial)["agent"] == "disabled"
    assert skips(initial)["comparison"] == "single_backend"
    assert skips(initial)["refinement"] == "accepted"
    assert "simulation" not in skips(initial)
    assert skips(final)["simulation"] == "not_requested"
    assert manifest(root)["shadow_status"] == "disabled"
    assert not list(root.glob("*/shadow_decisions.jsonl"))


@pytest.mark.parametrize(
    "event,decision",
    [("simulation_validation_failed", "escalate"), ("simulation_failed", "accept"), ("simulation_completed", "accept")],
)
def test_final_decision_preserves_initial_history(root, remote, monkeypatch, event, decision):
    monkeypatch.setattr(tasks, "OPENMM_ENABLED", True)
    run = Mock(return_value={"potential_energy": 1.0})
    if event == "simulation_failed":
        run.side_effect = RuntimeError("private failure")
    monkeypatch.setattr(tasks, "run_openmm_simulation", run)
    reason = "private reason" if event == "simulation_validation_failed" else None
    monkeypatch.setattr(tasks, "validate_simulation_metrics", lambda _: reason)
    result = tasks._run_prediction_core({"sequence": "A", "context": {"ligands": [{"name": "fixture"}]}})
    assert result["post_processing"]["decision"] == decision
    initial, final = decisions(root)
    assert "live_accept" in codes(initial) and event not in codes(initial)
    assert {event, "final", f"live_{decision}"} <= codes(final)
    assert "simulation" not in skips(final)
    assert "private" not in final.model_dump_json()


@pytest.mark.parametrize("mode", ["unconfigured", "terminal", "end_turn"])
def test_agent_decision_records_actual_policy_and_omits_reasoning(root, remote, monkeypatch, mode):
    from orchestrator import agent

    monkeypatch.setattr(tasks, "AGENT_ENABLED", True)
    monkeypatch.setattr(agent, "AGENT_API_KEY", "" if mode == "unconfigured" else "private key")
    monkeypatch.setattr(agent, "count_clashes", lambda _: 0)
    sdk = Mock()
    monkeypatch.setitem(sys.modules, "anthropic", sdk)
    block = SimpleNamespace(type="tool_use", name="accept_structure", input={"reasoning": "private reasoning"}, id="1")
    sdk.Anthropic.return_value.messages.create.return_value = SimpleNamespace(
        stop_reason="end_turn" if mode == "end_turn" else "tool_use", content=[] if mode == "end_turn" else [block]
    )
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["status"] == "completed"
    (row,) = decisions(root)
    assert row.selected_candidate_id is not None
    assert skips(row)["fixed_loop"] == "agent_enabled"
    assert "private" not in row.model_dump_json()
    if mode == "unconfigured":
        assert row.policy_name == "legacy_fixed"
        assert skips(row)["agent"] == "unconfigured"
        assert skips(row)["simulation"] == "agent_fallback"
        assert {"live_accept", "threshold_input"} <= codes(row)
        sdk.Anthropic.assert_not_called()
    else:
        assert row.policy_name == "legacy_agent"
        assert skips(row)["simulation"] == "not_requested"
        expected = {"agent_terminal", "live_accept"} if mode == "terminal" else {"agent_no_decision", "live_escalate"}
        assert expected <= codes(row)


def test_no_budget_preserves_live_refine_without_promising_another_iteration(root, remote, monkeypatch):
    monkeypatch.setattr(scoring, "PLDDT_ACCEPT_THRESHOLD", 95)
    monkeypatch.setattr(scoring, "PLDDT_REFINE_THRESHOLD", 80)
    monkeypatch.setattr(tasks, "REFINEMENT_MAX_ITERATIONS", 0)
    monkeypatch.setattr(tasks, "OPENMM_ENABLED", False)
    monkeypatch.setattr(tasks, "GROMACS_ENABLED", False)
    result = tasks._run_prediction_core({"sequence": "A", "context": {"ligands": [{"name": "fixture"}]}})
    assert result["post_processing"]["decision"] == "refine"
    initial, final = decisions(root)
    assert initial.outcome == final.outcome == "unresolved"
    assert "live_refine" in codes(initial)
    assert skips(initial)["refinement"] == "budget"
    assert skips(final)["simulation"] == "disabled"


def test_decision_write_failure_isolated(root, remote, monkeypatch, caplog):
    monkeypatch.setattr(capture.CaptureStore, "append_decision", Mock(side_effect=OSError("private path")))
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["status"] == "completed"
    data = manifest(root)
    assert data["decision_count"] == 0 and data["recording_errors"] == 2
    assert "decision recording failed" in caplog.text
    assert "private path" not in caplog.text


def test_shadow_disagreement_preserves_response_cache_and_live_history(root, remote, cache, monkeypatch):
    @capture.record_backend("fixture")
    def alternate(sequence, context, seed=0):
        pending = capture.active_attempt.get()
        if pending is not None:
            pending.ligand = "fixture"
            pending.preserve(io.BytesIO(b"alternate"), "alternate.pdb", 0, "structure", "angstrom")
        return StructurePrediction(
            structure_pdb="alternate", mean_plddt=72, plddt_scores=[72], model_name="boltz2", seed=seed
        )

    monkeypatch.setattr(tasks, "call_boltz", alternate)
    monkeypatch.setattr(tasks, "BOLTZ_ENABLED", True)
    monkeypatch.setattr(tasks, "ENSEMBLE_NUM_SEEDS", 1)
    monkeypatch.setattr(tasks, "random", Mock(randint=Mock(return_value=1)))
    monkeypatch.setattr(tasks, "align_and_compare_structures", lambda _: {})
    monkeypatch.setattr(tasks, "OPENMM_ENABLED", False)
    monkeypatch.setattr(tasks, "GROMACS_ENABLED", False)
    request = {"run_id": "same", "sequence": "A", "context": {"ligands": [{"smiles": "fixture"}]}}

    def run(enabled):
        monkeypatch.setattr(config, "CANDIDATE_CAPTURE_ENABLED", enabled)
        monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", enabled)
        events = []
        result = tasks._run_prediction_core(request, lambda *event: events.append(event))
        assert result["status"] == "completed"
        assert json.loads(cache.setex.call_args.args[2]) == result
        del result["created_at"], result["completed_at"]
        return result, events

    baseline = run(False)
    assert run(True) == baseline
    assert remote.call_count == cache.setex.call_count == 2
    assert baseline[0]["post_processing"]["decision"] == "accept"
    assert baseline[0]["ensemble_result"]["structure_pdb"] == remote.return_value.text
    initial, final = decisions(root)
    shadow = shadow_decision(root)
    snapshot = replay(root)
    assert snapshot.decisions == (initial, final, shadow)
    first, other = snapshot.candidates
    assert initial.selected_candidate_id == final.selected_candidate_id == first.candidate_id
    assert shadow.selected_candidate_id == other.candidate_id
    assert "live_ineligible" in codes(shadow)
    assert "live_accept" in codes(final)


@pytest.mark.parametrize(
    "context,expected", [({}, "live_eligible"), ({"ligands": [{"name": "missing"}]}, "unknown_request_identity")]
)
def test_shadow_checks_request_independently(root, remote, monkeypatch, context, expected):
    monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", True)
    monkeypatch.setattr(tasks, "OPENMM_ENABLED", False)
    monkeypatch.setattr(tasks, "GROMACS_ENABLED", False)
    tasks._run_prediction_core({"sequence": "A", "context": context})
    shadow = shadow_decision(root)
    assert expected in codes(shadow)
    live = decisions(root)[-1]
    assert live.selected_candidate_id is not None
    assert shadow.selected_candidate_id == (live.selected_candidate_id if not context else None)


@pytest.mark.parametrize("failure", ["assessment", "journal"])
def test_shadow_failure_preserves_live_execution(root, remote, monkeypatch, caplog, failure):
    monkeypatch.setattr(config, "CANDIDATE_SHADOW_ENABLED", True)
    append = capture.CaptureStore.append_decision

    def fail_shadow(store, decision):
        if decision.shadow_mode:
            raise OSError("private path")
        append(store, decision)

    if failure == "assessment":
        monkeypatch.setattr(capture, "assess_eligibility", Mock(side_effect=ValueError("private failure")))
    else:
        monkeypatch.setattr(capture.CaptureStore, "append_decision", fail_shadow)
    result = tasks._run_prediction_core({"sequence": "A"})
    assert result["status"] == "completed"
    assert "live_accept" in codes(decisions(root)[-1])
    data = manifest(root)
    assert data["shadow_status"] == "error" and data["shadow_decision_count"] == 0
    assert data["status"] == "incomplete"
    assert data["recording_errors"] == 1
    assert "shadow check failed" in caplog.text and "private" not in caplog.text
