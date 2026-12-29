"""Join independent labels to verified local candidate capture records."""

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from benchmarks.candidate_reference import OfflineReference
from benchmarks.candidate_replay import load_verified_record, local_file
from models.candidate_contract import AttemptStatus, Candidate, CandidateContract, Sha256


@dataclass(frozen=True)
class AttemptRow:
    attempt_id: UUID
    status: AttemptStatus
    candidate_ids: tuple[UUID, ...]
    reason: str | None


@dataclass(frozen=True)
class CandidateRow:
    candidate_id: UUID
    attempt_id: UUID
    output_rank: int | None
    structure_hash: str
    reference_label: bool | None
    reasons: tuple[str, ...]

    @property
    def eligible(self) -> bool:
        """Determine identity and invocation eligibility independently of the label."""
        return all(reason in {"missing_label", "null_label"} for reason in self.reasons)


@dataclass(frozen=True)
class OfflineEvaluation:
    record: CandidateContract
    attempts: tuple[AttemptRow, ...]
    candidates: tuple[CandidateRow, ...]

    @property
    def unresolved_reason(self) -> str | None:
        if not self.candidates:
            if any(f.code == "cache_hit" for row in self.record.decisions if not row.shadow_mode for f in row.findings):
                return "cache_hit"
            return "no_outputs"
        if not any(row.eligible for row in self.candidates):
            return "no_eligible_candidates"
        if not any(row.reference_label is not None for row in self.candidates):
            return "no_resolved_labels"
        return None


class RequestedIdentity(BaseModel):
    """A missing request cannot be inferred from the outputs being evaluated."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_min_length=1, str_strip_whitespace=True)
    sequence_identity: str
    assembly_identity: str
    ligand_identity: str | None


class IdentityMapping(BaseModel):
    """One possible canonical representation of a particular stored output."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_min_length=1, str_strip_whitespace=True)
    system_id: str
    candidate_id: UUID
    structure_hash: Sha256
    assembly_identity: str
    ligand_identity: str | None


def _identity_reason(
    candidate: Candidate, request: RequestedIdentity | None, alternatives: set[tuple[str, str | None]]
) -> str | None:
    if request is None:
        return "missing_request"
    if candidate.sequence_identity != request.sequence_identity:
        return "sequence_mismatch"
    if request.ligand_identity is not None and candidate.ligand_identity is None:
        return "missing_ligand"
    if len(alternatives) > 1:
        return "ambiguous_mapping"
    identity = next(iter(alternatives), (candidate.assembly_identity, candidate.ligand_identity))
    if identity != (request.assembly_identity, request.ligand_identity):
        return "identity_mismatch"
    return None


def read_offline_capture(
    directory: Path,
    references: tuple[OfflineReference, ...] = (),
    *,
    request: RequestedIdentity | dict | None = None,
    identity_mappings: tuple[IdentityMapping, ...] = (),
) -> OfflineEvaluation:
    """Verify the whole bank and all offline keys before assigning any labels.

    Supply the intended identities for worker captures. Standalone fixtures
    carry request.json. Mappings describe equivalent representations only,
    never alternate candidate IDs or permission to add a missing component.
    """
    record = load_verified_record(directory, verify_manifest=True)
    root = directory.resolve()
    requested = RequestedIdentity.model_validate(request) if request is not None else None
    if (root / "request.json").exists() or (root / "request.json").is_symlink():
        saved = RequestedIdentity.model_validate_json(local_file(root, "request.json").read_bytes())
        if requested is not None and saved != requested:
            raise ValueError("Request differs from stored request")
        requested = saved

    candidates = {candidate.candidate_id: candidate for candidate in record.candidates}

    def verify_key(row: OfflineReference | IdentityMapping) -> Candidate:
        if row.system_id != record.system_id:
            raise ValueError("Unknown system ID")
        candidate = candidates.get(row.candidate_id)
        if candidate is None:
            raise ValueError("Unknown candidate UUID")
        if candidate.structure_hash != row.structure_hash:
            raise ValueError("Mismatched structure hash")
        return candidate

    alternatives: dict[UUID, set[tuple[str, str | None]]] = {}
    for mapping in identity_mappings:
        candidate = verify_key(mapping)
        if (candidate.ligand_identity is None) != (mapping.ligand_identity is None):
            raise ValueError("Mapping cannot add or remove a ligand")
        alternatives.setdefault(mapping.candidate_id, set()).add((mapping.assembly_identity, mapping.ligand_identity))

    labels: dict[UUID, bool | None] = {}
    for reference in references:
        verify_key(reference)
        if reference.candidate_id in labels:
            raise ValueError("Duplicate or conflicting reference for candidate")
        labels[reference.candidate_id] = reference.reference_label

    attempts = {attempt.attempt_id: attempt for attempt in record.attempts}
    outputs: dict[UUID, list[UUID]] = {key: [] for key in attempts}
    rows = []
    for candidate in record.candidates:
        key = candidate.candidate_id
        outputs[candidate.attempt_id].append(key)
        status = attempts[candidate.attempt_id].status
        reasons = []
        if status != AttemptStatus.SUCCEEDED:
            reasons.append(f"attempt_{status.value}")
        mismatch = _identity_reason(candidate, requested, alternatives.get(key, set()))
        if mismatch:
            reasons.append(mismatch)
        if key not in labels:
            reasons.append("missing_label")
        elif labels[key] is None:
            reasons.append("null_label")
        rows.append(
            CandidateRow(
                candidate_id=key,
                attempt_id=candidate.attempt_id,
                output_rank=candidate.output_rank,
                structure_hash=candidate.structure_hash,
                reference_label=None if reasons else labels[key],
                reasons=tuple(reasons),
            )
        )
    attempt_rows = tuple(
        AttemptRow(
            attempt_id=attempt.attempt_id,
            status=attempt.status,
            candidate_ids=tuple(outputs[attempt.attempt_id]),
            reason=attempt.failure_reason,
        )
        for attempt in record.attempts
    )
    return OfflineEvaluation(record, attempt_rows, tuple(rows))
