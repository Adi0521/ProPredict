"""Validate a preassigned, versioned pilot sampling and split plan."""

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, model_validator

StableId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
VersionId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}$")]


class PilotSplit(str, Enum):
    PILOT = "pilot"
    DEVELOPMENT = "development"
    CALIBRATION = "calibration"
    LOCKED = "locked"


class PilotSystem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    system_id: StableId
    source_id: StableId
    source_version: VersionId
    reference_eligible: StrictBool
    exclusion_reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None
    split: PilotSplit
    protein_family_group_id: StableId
    pocket_group_id: StableId
    ligand_series_group_id: StableId
    related_system_group_id: StableId

    @model_validator(mode="after")
    def validate_eligibility(self) -> "PilotSystem":
        if self.reference_eligible == (self.exclusion_reason is not None):
            raise ValueError("Only excluded systems require an exclusion reason")
        return self


class PilotManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest_version: Literal["pilot-manifest-v1"]
    eligibility_version: Literal["reference-eligibility-v1"]
    split_policy_version: Literal["grouped-splits-v1"]
    ready: StrictBool
    target_system_count: int = Field(ge=1, strict=True)
    planned_draws_per_system: int = Field(ge=1, strict=True)
    systems: tuple[PilotSystem, ...]

    @model_validator(mode="after")
    def validate_plan(self) -> "PilotManifest":
        if self.target_system_count != 20:
            raise ValueError("Pilot plan target must be 20 eligible pilot systems")
        if self.planned_draws_per_system != 4:
            raise ValueError("Pilot plan must specify four planned draws per system")
        identifiers = [system.system_id for system in self.systems]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Duplicate stable system ID")
        eligible_pilot = sum(system.reference_eligible and system.split == PilotSplit.PILOT for system in self.systems)
        if eligible_pilot > self.target_system_count:
            raise ValueError("Plan exceeds 20 eligible pilot systems")
        if self.ready and eligible_pilot != self.target_system_count:
            raise ValueError("Ready pilot plan requires exactly 20 eligible pilot systems")

        # Every opaque group ID is a must-link constraint, including rows
        # excluded from reference evaluation. Checking all links per namespace
        # also catches transitive leakage through a row that bridges groups.
        assignment: dict[tuple[str, str], PilotSplit] = {}
        group_fields = (
            "protein_family_group_id",
            "pocket_group_id",
            "ligand_series_group_id",
            "related_system_group_id",
        )
        for system in self.systems:
            for field_name in group_fields:
                key = (field_name, getattr(system, field_name))
                previous = assignment.setdefault(key, system.split)
                if previous != system.split:
                    raise ValueError("Related systems assigned to different splits")
        return self
