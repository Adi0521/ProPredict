"""Validation tests for the opaque, preassigned pilot split plan."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from benchmarks.pilot_manifest import PilotManifest

PLAN = Path(__file__).parents[1] / "benchmarks" / "pilot_manifest_v1.json"


@pytest.fixture
def payload():
    return json.loads(PLAN.read_bytes())


def ready_payload():
    data = json.loads(PLAN.read_bytes())
    for index in range(20):
        group = index
        data["systems"].append(
            {
                "system_id": f"{index + 1:064x}",
                "source_id": f"source-{index % 3 + 1}",
                "source_version": f"catalog-v{index % 2 + 1}",
                "reference_eligible": True,
                "split": "pilot",
                "protein_family_group_id": f"family-pilot-{group}",
                "pocket_group_id": f"pocket-pilot-{group}",
                "ligand_series_group_id": f"ligand-series-pilot-{group}",
                "related_system_group_id": f"related-pilot-{group}",
            }
        )
    for index, split in enumerate(("development", "calibration", "locked")):
        data["systems"].append(
            {
                "system_id": f"{index + 21:064x}",
                "source_id": "evaluation-source",
                "source_version": "catalog-v1",
                "reference_eligible": False,
                "exclusion_reason": "evaluation_only",
                "split": split,
                "protein_family_group_id": f"family-{split}",
                "pocket_group_id": f"pocket-{split}",
                "ligand_series_group_id": f"ligand-series-{split}",
                "related_system_group_id": f"related-{split}",
            }
        )
    data["ready"] = True
    return data


def test_checked_in_manifest_is_an_empty_draft(payload):
    manifest = PilotManifest.model_validate(payload)
    assert manifest.target_system_count == 20
    assert manifest.planned_draws_per_system == 4
    assert not manifest.ready
    assert manifest.systems == ()


def test_ready_plan_requires_twenty_eligible_pilot_systems():
    manifest = PilotManifest.model_validate(ready_payload())
    assert manifest.ready
    assert sum(system.reference_eligible and system.split.value == "pilot" for system in manifest.systems) == 20


@pytest.mark.parametrize(
    "change",
    [
        lambda data: data.update(manifest_version="pilot-manifest-v2"),
        lambda data: data.update(eligibility_version="reference-eligibility-v2"),
        lambda data: data.update(split_policy_version="grouped-splits-v2"),
        lambda data: data.update(target_system_count=19),
        lambda data: data.update(planned_draws_per_system=3),
        lambda data: data.update(ready=True),
    ],
)
def test_rejects_unversioned_or_inconsistent_plan(change, payload):
    change(payload)
    with pytest.raises(ValidationError):
        PilotManifest.model_validate(payload)


def test_rejects_cross_split_link_even_through_excluded_bridge():
    payload = ready_payload()
    first, bridge, last = payload["systems"][:3]
    first["protein_family_group_id"] = "family-shared-link"
    bridge["protein_family_group_id"] = "family-shared-link"
    bridge["related_system_group_id"] = "related-excluded-bridge"
    bridge["reference_eligible"] = False
    bridge["exclusion_reason"] = "planned_exclusion_example"
    last["related_system_group_id"] = "related-excluded-bridge"
    # Put the final row in a different split. Excluded rows still carry must-link
    # constraints and cannot be used to hide a transitive split leak.
    last["split"] = "development"
    payload["ready"] = False
    with pytest.raises(ValidationError, match="different splits"):
        PilotManifest.model_validate(payload)


@pytest.mark.parametrize(
    "field", ["protein_family_group_id", "pocket_group_id", "ligand_series_group_id", "related_system_group_id"]
)
def test_each_group_is_global_across_sources(field):
    data = ready_payload()
    first, second = data["systems"][:2]
    assert first["source_id"] != second["source_id"]
    second[field] = first[field]
    PilotManifest.model_validate(data)
    data["ready"] = False
    second["split"] = "locked"
    with pytest.raises(ValidationError, match="different splits"):
        PilotManifest.model_validate(data)


@pytest.mark.parametrize(
    "edits",
    [
        {"source_version": ""},
        {"reference_eligible": "True"},
        {"reference_eligible": False},
        {"reference_eligible": False, "exclusion_reason": " "},
        {"exclusion_reason": "conflicting"},
        {"system_id": f"{2:064x}"},
    ],
)
def test_invalid_system_metadata(edits):
    data = ready_payload()
    data["ready"] = False
    data["systems"][0].update(edits)
    with pytest.raises(ValidationError):
        PilotManifest.model_validate(data)


def test_only_eligible_pilot_systems_count():
    data = ready_payload()
    data["systems"][0].update(reference_eligible=False, exclusion_reason="unresolved_reference")
    data["systems"][-1].update(reference_eligible=True, exclusion_reason=None)
    with pytest.raises(ValidationError, match="exactly 20"):
        PilotManifest.model_validate(data)
    data = ready_payload()
    data["ready"] = False
    data["systems"].append({**data["systems"][0], "system_id": "extra"})
    with pytest.raises(ValidationError, match="exceeds"):
        PilotManifest.model_validate(data)


def test_rejects_extra_fields_and_unknown_split(payload):
    payload["unreviewed"] = True
    with pytest.raises(ValidationError):
        PilotManifest.model_validate(payload)
    payload.pop("unreviewed")
    payload["systems"].append(ready_payload()["systems"][0])
    payload["systems"][0]["split"] = "holdout"
    with pytest.raises(ValidationError):
        PilotManifest.model_validate(payload)
