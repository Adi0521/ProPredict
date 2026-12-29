"""Filesystem storage for one capture. Only generated IDs enter directory names."""

import hashlib
import json
from pathlib import Path
from typing import BinaryIO
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from models.candidate_contract import ArtifactReference, Attempt, Candidate, CandidateContract, Decision

_FORMATS = {"cif", "pdb", "npz", "json"}


class ArtifactEntry(BaseModel):
    """One logical reference. Two ranks or attempts may share the same stored bytes."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    attempt_id: UUID
    output_rank: NonNegativeInt | None
    source_name: str
    artifact: ArtifactReference


def _digest(source: BinaryIO, destination: BinaryIO | None = None) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
        if destination is not None:
            destination.write(chunk)
    return digest.hexdigest()


class CaptureStore:
    def __init__(self, root: str, capture_id: UUID):
        if not root.strip():
            raise ValueError("CANDIDATE_CAPTURE_DIR is empty")
        self.directory = Path(root) / str(capture_id)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=False)

    def append_attempt(self, attempt: Attempt) -> None:
        """Keep completed calls available even if the worker stops before finalization."""
        with (self.directory / "attempts.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(attempt.model_dump_json() + "\n")

    def preserve(self, source: BinaryIO, *, kind: str, extension: str, units: str) -> ArtifactReference:
        """Stream, verify and atomically publish within the private run directory."""
        if extension not in _FORMATS:
            raise ValueError("Unsupported artifact format")
        directory = self.directory / "artifacts"
        directory.mkdir(mode=0o700, exist_ok=True)
        pending = directory / f".{uuid4()}.tmp"
        try:
            with pending.open("xb") as output:
                digest = _digest(source, output)
            target = directory / f"{digest}.{extension}"
            existing = target.exists()
            with (target if existing else pending).open("rb") as stored:
                if _digest(stored) != digest:
                    raise ValueError("Artifact digest mismatch")
            if not existing:
                pending.replace(target)
            return ArtifactReference(
                artifact_type=kind,
                format=extension,
                units=units,
                sha256=digest,
                uri=target.relative_to(self.directory).as_posix(),
            )
        finally:
            pending.unlink(missing_ok=True)

    def append_artifact(self, entry: ArtifactEntry) -> None:
        with (self.directory / "artifacts.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(entry.model_dump_json() + "\n")

    def append_candidate(self, candidate: Candidate) -> None:
        with (self.directory / "candidates.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(candidate.model_dump_json() + "\n")

    def append_decision(self, decision: Decision) -> None:
        journal = "shadow_decisions.jsonl" if decision.shadow_mode else "decisions.jsonl"
        with (self.directory / journal).open("a", encoding="utf-8") as stream:
            stream.write(decision.model_dump_json() + "\n")

    def _verify_artifacts(self, record: CandidateContract) -> None:
        # Recheck stored bytes at publication. Multiple outputs can share one file.
        verified = set()
        directory = self.directory / "artifacts"
        if directory.is_symlink():
            raise ValueError("Unexpected artifact directory link")
        for candidate in record.candidates:
            for ref in (candidate.structure_artifact, *candidate.confidence_artifacts):
                if ref.format not in _FORMATS or ref.uri != f"artifacts/{ref.sha256}.{ref.format}":
                    raise ValueError("Unexpected capture artifact path")
                if ref.uri in verified:
                    continue
                path = self.directory / ref.uri
                if path.is_symlink() or not path.is_file():
                    raise ValueError("Missing or linked capture artifact")
                with path.open("rb") as stored:
                    if _digest(stored) != ref.sha256:
                        raise ValueError("Capture artifact digest mismatch")
                verified.add(ref.uri)

    def publish_contract(self, record: CandidateContract) -> str:
        """Validate the on-disk representation and all referenced files before rename."""
        pending = self.directory / f".contract-{uuid4()}.tmp"
        try:
            with pending.open("xb") as stream:
                stream.write(record.model_dump_json().encode() + b"\n")
            payload = pending.read_bytes()
            restored = CandidateContract.model_validate_json(payload)
            if restored != record:
                raise ValueError("Capture contract did not round-trip")
            self._verify_artifacts(restored)
            digest = hashlib.sha256(payload).hexdigest()
            pending.replace(self.directory / "contract.json")
            return digest
        finally:
            pending.unlink(missing_ok=True)

    def write_manifest(self, manifest: dict) -> None:
        # One writer per capture. Interrupted writes leave the previous state intact.
        pending = self.directory / ".manifest.tmp"
        try:
            pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            pending.replace(self.directory / "manifest.json")
        finally:
            pending.unlink(missing_ok=True)
