"""Versioned prediction records shared by runtime capture and offline readers.

The public API models live in models.schemas. Experimental labels are kept
outside these records. Artifact digests refer to the exact stored file bytes.
"""

import hashlib
from datetime import datetime, timezone
from enum import Enum
from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, model_validator


def _as_utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)


UtcTimestamp = Annotated[AwareDatetime, AfterValidator(_as_utc)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Measurement = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class _Record(BaseModel):
    # Tuples preserve JSON arrays while keeping nested record collections immutable.
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True, str_min_length=1)


class ResourceCost(_Record):
    """Totals per invocation. None means unmeasured, including on a failed call."""

    wall_seconds: Measurement | None = None
    cpu_seconds: Measurement | None = None
    gpu_seconds: Measurement | None = None
    peak_memory_bytes: int | None = Field(default=None, ge=0, strict=True)
    cost_usd: Measurement | None = None


class AttemptStatus(str, Enum):
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"


class Attempt(_Record):
    """One finished invocation. A retry receives its own attempt ID."""

    attempt_id: UUID
    system_id: str
    run_id: str
    backend: str
    backend_version: str | None = None
    config_fingerprint: str
    seed: int | None = Field(default=None, strict=True)
    cache_source: str | None = None
    status: AttemptStatus
    failure_reason: str | None = None
    started_at: UtcTimestamp
    finished_at: UtcTimestamp
    cost: ResourceCost

    @model_validator(mode="after")
    def _check_completion(self) -> "Attempt":
        if self.finished_at < self.started_at:
            raise ValueError("finished_at precedes started_at")
        if self.status in (AttemptStatus.PARTIAL, AttemptStatus.FAILED) and self.failure_reason is None:
            raise ValueError("Partial and failed attempts require a failure_reason")
        return self


class ArtifactReference(_Record):
    """A preserved artifact, addressable by URI or relative fixture path."""

    artifact_type: str
    uri: str
    sha256: Sha256
    format: str
    units: str | None = None

    def verify_bytes(self, content: bytes) -> None:
        """Check bytes supplied by the reader without opening an untrusted URI."""
        if hashlib.sha256(content).hexdigest() != self.sha256:
            raise ValueError(f"Artifact digest mismatch for {self.uri}")


class Candidate(_Record):
    """One output and its original evidence. Copies may share an artifact digest."""

    candidate_id: UUID
    attempt_id: UUID
    parent_candidate_id: UUID | None = None
    structure_hash: Sha256
    structure_artifact: ArtifactReference
    output_rank: int | None = Field(default=None, ge=0, strict=True)
    sequence_identity: str
    assembly_identity: str
    ligand_identity: str | None = None
    confidence_artifacts: tuple[ArtifactReference, ...]
    created_at: UtcTimestamp

    @model_validator(mode="after")
    def _check_identity(self) -> "Candidate":
        if self.parent_candidate_id == self.candidate_id:
            raise ValueError("A candidate cannot be its own parent")
        if self.structure_hash != self.structure_artifact.sha256:
            raise ValueError("structure_hash must match structure_artifact.sha256")
        return self


class DecisionOutcome(str, Enum):
    SUPPORTED_WITHIN_SCOPE = "supported_within_scope"
    ADDITIONAL_ACTION = "additional_action"
    UNRESOLVED = "unresolved"
    INVALID = "invalid"


class Finding(_Record):
    code: str
    candidate_id: UUID | None = None
    severity: Literal["info", "warning", "error"]
    message: str


class SkippedStage(_Record):
    stage: str
    reason_code: str
    message: str


class Decision(_Record):
    """One policy evaluation. Shadow decisions do not influence live execution."""

    decision_id: UUID
    system_id: str
    run_id: str
    policy_name: str
    policy_version: str
    policy_fingerprint: str
    considered_candidate_ids: tuple[UUID, ...]
    selected_candidate_id: UUID | None = None
    outcome: DecisionOutcome
    findings: tuple[Finding, ...]
    skipped_stages: tuple[SkippedStage, ...]
    reason: str
    shadow_mode: StrictBool
    created_at: UtcTimestamp

    @model_validator(mode="after")
    def _check_selection(self) -> "Decision":
        considered = set(self.considered_candidate_ids)
        if len(considered) != len(self.considered_candidate_ids):
            raise ValueError("Duplicate considered candidate ID")
        if self.selected_candidate_id is not None and self.selected_candidate_id not in considered:
            raise ValueError("Selected candidate must be among the considered candidates")
        if self.outcome == DecisionOutcome.SUPPORTED_WITHIN_SCOPE and self.selected_candidate_id is None:
            raise ValueError("A supported decision requires a selected candidate")
        return self


class CandidateContract(_Record):
    """Snapshot of one run for one system. The version is required on read."""

    schema_version: Literal["1.0.0"]
    run_id: str
    system_id: str
    attempts: tuple[Attempt, ...]
    candidates: tuple[Candidate, ...]
    decisions: tuple[Decision, ...]
    created_at: UtcTimestamp

    def matching_candidates(
        self, *, sequence_identity: str, assembly_identity: str, ligand_identity: str | None
    ) -> tuple[Candidate, ...]:
        """Match declared identities exactly, preserving order. This does not verify artifact contents."""
        return tuple(
            candidate
            for candidate in self.candidates
            if candidate.sequence_identity == sequence_identity
            and candidate.assembly_identity == assembly_identity
            and candidate.ligand_identity == ligand_identity
        )

    def _successful_output_ids(self) -> set[UUID]:
        succeeded = {a.attempt_id for a in self.attempts if a.status == AttemptStatus.SUCCEEDED}
        return {c.candidate_id for c in self.candidates if c.attempt_id in succeeded}

    def eligible_candidates(
        self, *, sequence_identity: str, assembly_identity: str, ligand_identity: str | None
    ) -> tuple[Candidate, ...]:
        """Return identity matches from successful calls. Artifact verification is separate."""
        selectable = self._successful_output_ids()
        matches = self.matching_candidates(
            sequence_identity=sequence_identity, assembly_identity=assembly_identity, ligand_identity=ligand_identity
        )
        return tuple(candidate for candidate in matches if candidate.candidate_id in selectable)

    @model_validator(mode="after")
    def _check_records(self) -> "CandidateContract":
        attempts = {attempt.attempt_id: attempt for attempt in self.attempts}
        if len(attempts) != len(self.attempts):
            raise ValueError("Duplicate attempt ID")
        candidate_ids = {candidate.candidate_id for candidate in self.candidates}
        if len(candidate_ids) != len(self.candidates):
            raise ValueError("Duplicate candidate ID")
        if len({decision.decision_id for decision in self.decisions}) != len(self.decisions):
            raise ValueError("Duplicate decision ID")

        for attempt in self.attempts:
            if attempt.run_id != self.run_id or attempt.system_id != self.system_id:
                raise ValueError(f"Attempt {attempt.attempt_id} belongs to a different run or system")

        self._check_outputs(attempts, candidate_ids)
        # Retained outputs can be considered and annotated even if the invocation failed.
        selectable = self._successful_output_ids()
        for decision in self.decisions:
            if decision.run_id != self.run_id or decision.system_id != self.system_id:
                raise ValueError(f"Decision {decision.decision_id} belongs to a different run or system")
            for candidate_id in decision.considered_candidate_ids:
                if candidate_id not in candidate_ids:
                    raise ValueError(f"Decision {decision.decision_id} considers unknown candidate {candidate_id}")
            if decision.selected_candidate_id is not None and decision.selected_candidate_id not in selectable:
                raise ValueError(f"Decision {decision.decision_id} must select from a successful attempt")
            for finding in decision.findings:
                if finding.candidate_id is not None and finding.candidate_id not in candidate_ids:
                    raise ValueError(f"Finding {finding.code} references unknown candidate {finding.candidate_id}")
        return self

    def _check_outputs(self, attempts: dict[UUID, Attempt], candidate_ids: set[UUID]) -> None:
        # An empty rank set still counts as output when the backend did not rank it.
        ranks_by_attempt: dict[UUID, set[int]] = {}
        lineage = TopologicalSorter()
        for candidate in self.candidates:
            attempt_id = candidate.attempt_id
            if attempt_id not in attempts:
                raise ValueError(f"Candidate {candidate.candidate_id} references unknown attempt {attempt_id}")
            ranks = ranks_by_attempt.setdefault(attempt_id, set())
            if candidate.output_rank is not None:
                if candidate.output_rank in ranks:
                    raise ValueError(f"Duplicate output rank {candidate.output_rank} for attempt {attempt_id}")
                ranks.add(candidate.output_rank)

            parent = candidate.parent_candidate_id
            if parent is not None:
                if parent not in candidate_ids:
                    raise ValueError(f"Candidate {candidate.candidate_id} references unknown parent {parent}")
                lineage.add(candidate.candidate_id, parent)

        for attempt_id, attempt in attempts.items():
            if attempt.status == AttemptStatus.SUCCEEDED and attempt_id not in ranks_by_attempt:
                raise ValueError(f"Successful attempt {attempt_id} has no candidates")

        # Check the full graph so parents may follow children in the serialized list.
        try:
            lineage.prepare()
        except CycleError as exc:
            raise ValueError(f"Cycle in candidate lineage involving {exc.args[1][0]}") from exc
