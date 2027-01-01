"""Synthetic-only tests for pilot feasibility bookkeeping."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks.offline_reader import OfflineEvaluation, read_offline_capture
from benchmarks.pilot_feasibility import summarize_pilot
from benchmarks.pilot_manifest import PilotManifest

ROOT = Path(__file__).parent / "fixtures" / "candidate_contract"


def _manifest():
    systems = []

    def add(system_id, split="pilot", eligible=True, exclusion=None, groups=None):
        groups = groups or (system_id, system_id, system_id, system_id)
        systems.append(
            {
                "system_id": system_id,
                "source_id": "source",
                "source_version": "v1",
                "reference_eligible": eligible,
                "exclusion_reason": exclusion,
                "split": split,
                "protein_family_group_id": groups[0],
                "pocket_group_id": groups[1],
                "ligand_series_group_id": groups[2],
                "related_system_group_id": groups[3],
            }
        )

    add("synthetic-system", groups=("family-a", "pocket-a", "ligand-a", "related-a"))
    add("pilot-b", groups=("family-b", "pocket-bridge", "ligand-b", "related-b"))
    add(
        "excluded-bridge",
        eligible=False,
        exclusion="not_reference_eligible",
        groups=("family-a", "pocket-bridge", "ligand-a", "related-a"),
    )
    add("pilot-c")
    add("development-d", split="development", eligible=False, exclusion="development_only")
    payload = {
        "manifest_version": "pilot-manifest-v1",
        "eligibility_version": "reference-eligibility-v1",
        "split_policy_version": "grouped-splits-v1",
        "ready": False,
        "target_system_count": 20,
        "planned_draws_per_system": 4,
        "systems": systems,
    }
    return PilotManifest.model_validate(payload)


def test_summarizes_attempts_failures_resources_and_grouped_enrollment():
    evaluation = read_offline_capture(ROOT)
    report = summarize_pilot(_manifest(), {"synthetic-system": (evaluation,), "pilot-b": ()})
    overall = report["overall"]
    assert overall["enrolled_system_count"] == 3
    assert overall["attempted_system_count"] == 2
    assert overall["unattempted_system_count"] == 1
    assert overall["planned_draw_count"] == 12
    assert overall["actual_invocation_count"] == 3
    assert overall["candidate_output_count"] == 2
    assert overall["failed_call_count"] == 1
    assert overall["eligible_output_count"] == 1
    assert overall["missing_label_count"] == 2
    assert overall["mapping_issue_count"] == 1
    assert overall["reason_counts"]["missing_ligand"] == 1
    assert overall["missing_capture_count"] == 1
    assert overall["resource_coverage"]["wall_seconds"] == {"known_sum": 3.0, "unknown_count": 1, "total": None}
    assert report["conservative_independent_group_count"] == 2
    assert report["attempted_conservative_independent_group_count"] == 1
    capture = next(row for row in report["systems"] if row["system_id"] == "synthetic-system")
    assert capture["planned_draw_count"] == 4
    assert capture["resource_coverage"]["wall_seconds"] == {
        "known_sum": 3.0,
        "unknown_count": 0,
        "total": 3.0,
    }
    assert capture["resource_coverage"]["gpu_seconds"]["total"] == 0.0
    assert capture["resource_coverage"]["cost_usd"]["unknown_count"] == 3
    assert capture["resource_coverage"]["cost_usd"]["total"] is None
    missing = next(row for row in report["systems"] if row["system_id"] == "pilot-b")
    assert missing["reason_counts"] == {"missing_capture": 1}
    assert missing["resource_coverage"]["wall_seconds"]["total"] is None
    json.dumps(report)


@pytest.mark.parametrize("system_id", ["unknown", "excluded-bridge", "development-d"])
def test_rejects_unknown_excluded_or_nonpilot_attempts(system_id):
    with pytest.raises(ValueError, match="Unknown, excluded, or non-pilot"):
        summarize_pilot(_manifest(), {system_id: ()})


def test_rejects_mismatched_capture_system():
    evaluation = read_offline_capture(ROOT)
    with pytest.raises(ValueError, match="does not match ledger"):
        summarize_pilot(_manifest(), {"pilot-b": (evaluation,)})


def test_rejects_repeated_run_or_attempt_accounting():
    evaluation = read_offline_capture(ROOT)
    with pytest.raises(ValueError, match="Run .* accounted more than once"):
        summarize_pilot(_manifest(), {"synthetic-system": (evaluation, evaluation)})

    other_run = evaluation.record.model_copy(update={"run_id": "another-run"})
    other = OfflineEvaluation(other_run, evaluation.attempts, evaluation.candidates)
    with pytest.raises(ValueError, match="Attempt .* accounted to multiple runs"):
        summarize_pilot(_manifest(), {"synthetic-system": (evaluation, other)})


def test_resource_sums_keep_known_failure_costs_and_unknown_totals():
    evaluation = read_offline_capture(ROOT)
    attempts = list(evaluation.record.attempts)
    attempts[2] = attempts[2].model_copy(
        update={"cost": attempts[2].cost.model_copy(update={"wall_seconds": None, "cost_usd": 2.5})}
    )
    record = evaluation.record.model_copy(update={"attempts": tuple(attempts)})
    modified = replace(evaluation, record=record)
    resources = summarize_pilot(_manifest(), {"synthetic-system": (modified,)})["overall"]["resource_coverage"]
    assert resources["wall_seconds"] == {"known_sum": 2.0, "unknown_count": 1, "total": None}
    assert resources["cost_usd"] == {"known_sum": 2.5, "unknown_count": 2, "total": None}


def test_counts_partial_calls_and_whole_run_cache_hits():
    evaluation = read_offline_capture(ROOT)
    attempts = list(evaluation.record.attempts)
    attempts[2] = attempts[2].model_copy(update={"status": "partial"})
    partial_record = evaluation.record.model_copy(update={"attempts": tuple(attempts)})
    partial = OfflineEvaluation(partial_record, evaluation.attempts, evaluation.candidates)
    partial_report = summarize_pilot(_manifest(), {"synthetic-system": (partial,)})["systems"][0]
    assert partial_report["partial_call_count"] == 1

    decision = evaluation.record.decisions[0].model_copy(update={"shadow_mode": False})
    finding = decision.findings[0].model_copy(update={"code": "cache_hit"})
    decision = decision.model_copy(update={"findings": (finding,)})
    cached_record = evaluation.record.model_copy(update={"attempts": (), "candidates": (), "decisions": (decision,)})
    cached = OfflineEvaluation(cached_record, (), ())
    cache_report = summarize_pilot(_manifest(), {"synthetic-system": (cached,)})["systems"][0]
    assert cache_report["cache_hit_count"] == 1
    assert cache_report["actual_invocation_count"] == 0


def test_empty_ledger_has_no_attempted_systems():
    report = summarize_pilot(_manifest(), {})
    assert report["overall"]["attempted_system_count"] == 0
    assert report["overall"]["unattempted_system_count"] == 3
    assert report["attempted_conservative_independent_group_count"] == 0
    assert report["systems"] == []


def test_lost_capture_among_repeated_launches_retains_known_cost_and_denominator():
    ledger = {"synthetic-system": (read_offline_capture(ROOT), None, None)}
    report = summarize_pilot(_manifest(), ledger)
    assert report["overall"]["attempted_system_count"] == 1
    for row in (report["overall"], report["systems"][0]):
        assert row["actual_invocation_count"] == 3
        assert row["capture_count"] == 1
        assert row["missing_capture_count"] == row["reason_counts"]["missing_capture"] == 2
        assert row["resource_coverage"]["wall_seconds"] == {"known_sum": 3.0, "unknown_count": 2, "total": None}


def test_multiple_runs_do_not_inflate_denominator_or_hide_ambiguous_outputs(tmp_path):
    import shutil
    from uuid import uuid4

    first = read_offline_capture(ROOT)
    directory = tmp_path / "repeat"
    shutil.copytree(ROOT, directory)
    path = directory / "contract.json"
    raw = json.loads(path.read_bytes())
    raw["run_id"] = "second"
    raw["decisions"] = []
    new_ids = {row["attempt_id"]: str(uuid4()) for row in raw["attempts"]}
    for row in raw["attempts"]:
        row.update(run_id="second", attempt_id=new_ids[row["attempt_id"]])
    for row in raw["candidates"]:
        row.update(candidate_id=str(uuid4()), attempt_id=new_ids[row["attempt_id"]])
    path.write_text(json.dumps(raw))
    second = read_offline_capture(directory)
    incomplete, complete = second.candidates
    second = replace(second, candidates=(incomplete, replace(complete, reasons=("ambiguous_mapping", "null_label"))))
    totals = summarize_pilot(_manifest(), {"synthetic-system": (first, second)})["overall"]
    assert totals["attempted_system_count"] == 1
    assert totals["capture_count"] == 2
    assert totals["actual_invocation_count"] == 6
    assert totals["candidate_output_count"] == 4
    assert totals["reason_counts"]["ambiguous_mapping"] == 1
    assert totals["mapping_issue_count"] == 3
    assert totals["resource_coverage"]["wall_seconds"]["total"] == 6.0
