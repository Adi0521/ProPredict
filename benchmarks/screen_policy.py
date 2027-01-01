"""Immutable policy for offline source screening, independent of scored endpoints."""

import hashlib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from benchmarks.reference_tiers import _BLOCK, _REVIEW, _UNCERTAIN

DEFAULT_POLICY = Path(__file__).with_name("pocket_screen_v1.json")
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
PRIORITIES = ("standard", "tag_only", "component", "construct", "other", "manual", "missing_evidence")


class ScreenPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: Literal["pocket-screen-v1"]
    release: Literal["PLINDER-2026-09"]
    max_resolution: Positive
    pocket_radius: Positive
    coordinate_tolerance: Positive
    method: Literal["X-RAY DIFFRACTION"]
    assembly: Literal["monomeric"]
    protein_chains: Literal[1]
    covalent_ligands: Literal[0]
    proper_ligands: Literal[1]
    require_source_validation: Literal[True]
    blocked_flags: tuple[str, ...]
    sensitivity_flags: tuple[str, ...]
    review_flags: tuple[str, ...]
    group_fields: tuple[str, ...]
    priorities: tuple[str, ...]

    @model_validator(mode="after")
    def validate_rules(self):
        flags = self.blocked_flags + self.sensitivity_flags + self.review_flags
        if len(flags) != len(set(flags)) or set(flags) != set(_BLOCK + _REVIEW + _UNCERTAIN):
            raise ValueError("each supported flag must have exactly one disposition")
        if set(self.priorities) != set(PRIORITIES) or len(self.priorities) != len(PRIORITIES):
            raise ValueError("expected each review priority once")
        if self.group_fields not in [
            ("entry", "ccd", "sequence", "structure", "pocket_50", field) for field in ("ligand_50", "ligand_70")
        ]:
            raise ValueError("unsupported release grouping")
        return self

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


def load_policy(path: Path | None = None) -> ScreenPolicy:
    return ScreenPolicy.model_validate_json((path or DEFAULT_POLICY).read_bytes())
