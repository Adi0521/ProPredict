"""Verify local candidate contracts without network access or backend calls."""

import hashlib
import json
from pathlib import Path

from models.candidate_contract import CandidateContract


def local_file(root: Path, uri: str) -> Path:
    """Require a regular file inside the resolved capture or fixture directory."""
    path = (root / uri).resolve()
    if Path(uri).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Expected a local path within the fixture: {uri}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing artifact or capture file: {uri}")
    return path


def _verify_manifest(root: Path, record: CandidateContract, payload: bytes) -> None:
    path = root / "manifest.json"
    if not path.exists() and not path.is_symlink():
        # Standalone v1 fixtures carry a request. A worker's journals are never
        # evidence of publication, even if a request was copied in afterward.
        journals = ("attempts", "artifacts", "candidates", "decisions", "shadow_decisions")
        if (root / "request.json").is_file() and not any((root / f"{name}.jsonl").exists() for name in journals):
            local_file(root, "request.json")
            return
        raise ValueError("Missing capture manifest")
    manifest = json.loads(local_file(root, "manifest.json").read_bytes())
    if not isinstance(manifest, dict) or manifest.get("status") != "complete":
        raise ValueError("Capture manifest is not complete")
    if manifest.get("recording_errors", 0) != 0:
        raise ValueError("Capture manifest reports recording errors")
    shadow_count = sum(decision.shadow_mode for decision in record.decisions)
    checks = {
        "contract_sha256": hashlib.sha256(payload).hexdigest(),
        "schema_version": record.schema_version,
        "run_id": record.run_id,
        "system_id": record.system_id,
        "attempt_count": len(record.attempts),
        "candidate_count": len(record.candidates),
        "decision_count": len(record.decisions) - shadow_count,
        "shadow_decision_count": shadow_count,
    }
    for key, expected in checks.items():
        actual = manifest.get(key)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"Capture manifest {key} does not match contract")


def load_verified_record(directory: Path, *, verify_manifest: bool = False) -> CandidateContract:
    """Check artifact bytes. Offline evaluation also requires a published capture."""
    root = directory.resolve()
    contract_bytes = local_file(root, "contract.json").read_bytes()
    record = CandidateContract.model_validate_json(contract_bytes)
    if verify_manifest:
        _verify_manifest(root, record, contract_bytes)
    for candidate in record.candidates:
        for artifact in (candidate.structure_artifact, *candidate.confidence_artifacts):
            path = local_file(root, artifact.uri)
            artifact.verify_bytes(path.read_bytes())
    return record
