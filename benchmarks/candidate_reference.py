"""Offline reference rows. Nothing in the runtime imports this module."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, StrictBool

from models.candidate_contract import CandidateContract, Sha256


class OfflineReference(BaseModel):
    """One independently supplied label, joined only after selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system_id: str
    candidate_id: UUID
    structure_hash: Sha256
    reference_label: StrictBool | None

    def label_for(self, record: CandidateContract, selected_id: UUID, structure_bytes: bytes) -> bool | None:
        if self.system_id != record.system_id or self.candidate_id != selected_id:
            raise ValueError("Reference does not match the selected system and candidate")
        candidate = next((c for c in record.candidates if c.candidate_id == selected_id), None)
        if candidate is None or candidate.structure_hash != self.structure_hash:
            raise ValueError("Missing candidate or mismatched reference digest")
        candidate.structure_artifact.verify_bytes(structure_bytes)
        return self.reference_label
