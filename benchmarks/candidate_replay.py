"""Read local candidate fixtures without network access or backend calls."""

from pathlib import Path

from models.candidate_contract import CandidateContract


def load_verified_record(directory: Path) -> CandidateContract:
    """Verify every artifact before returning a contract for offline replay."""
    root = directory.resolve()
    record = CandidateContract.model_validate_json((root / "contract.json").read_bytes())
    for candidate in record.candidates:
        for artifact in (candidate.structure_artifact, *candidate.confidence_artifacts):
            path = (root / artifact.uri).resolve()
            if Path(artifact.uri).is_absolute() or not path.is_relative_to(root):
                raise ValueError(f"Expected a local path within the fixture: {artifact.uri}")
            if not path.is_file():
                raise FileNotFoundError(f"Missing artifact for {candidate.candidate_id}: {artifact.uri}")
            artifact.verify_bytes(path.read_bytes())
    return record
