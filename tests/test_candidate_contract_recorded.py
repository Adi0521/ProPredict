"""Replay the local demo recording without contacting model services."""

import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
import pytest
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

from benchmarks.candidate_replay import load_verified_record
from models.candidate_contract import CandidateContract
from orchestrator.backends.esmfold import _parse_plddt_from_pdb

ROOT = Path(__file__).parent / "fixtures" / "candidate_contract" / "recorded"
REQUEST = json.loads((ROOT / "request.json").read_bytes())


def test_recorded_output_and_preflight_failure():
    record = load_verified_record(ROOT)
    assert CandidateContract.model_validate_json(record.model_dump_json()) == record
    success, failure, complete = record.attempts
    assert success.status == "succeeded" and success.cache_source
    assert failure.status == "failed" and "has no SMILES" in failure.failure_reason
    candidate, complex_output = record.candidates
    assert complete.status == "succeeded" and complete.attempt_id == complex_output.attempt_id
    assert record.eligible_candidates(**REQUEST) == (complex_output,)
    assert candidate.attempt_id == success.attempt_id
    assert candidate.structure_hash == "eacfb9f4c0e25b61b92b3c6b6a2c0960b3bd6d923228a9131a823e1289c99b30"
    (confidence,) = candidate.confidence_artifacts
    assert confidence.sha256 == candidate.structure_hash
    assert confidence.units == "fraction"
    scores = _parse_plddt_from_pdb((ROOT / confidence.uri).read_text())
    assert len(scores) == len(candidate.sequence_identity) == 33
    assert mean(scores) == pytest.approx(76.63636363636)
    # Remove the successful complex invocation and its output, leaving the failed call intact.
    reduced = record.model_dump()
    reduced["candidates"] = [candidate]
    reduced["attempts"] = [success, failure]
    assert not CandidateContract(**reduced).eligible_candidates(**REQUEST)


def test_native_confidence_matches_recorded_structure():
    record = load_verified_record(ROOT)
    (candidate,) = record.eligible_candidates(**REQUEST)
    config = (ROOT / "config.json").read_bytes()
    assert sha256(config).hexdigest() == record.attempts[-1].config_fingerprint
    assert json.loads(config)["request"] == REQUEST
    assert candidate.structure_hash == "f4303e1901fec7826211bd479a110d4aa086ae4b008accc7416bf436e161f6c1"
    refs = {a.artifact_type: a for a in candidate.confidence_artifacts}
    summary = json.loads((ROOT / refs["confidence_summary"].uri).read_bytes())
    assert summary["confidence_score"] == pytest.approx(0.77388376)
    assert summary["complex_plddt"] == pytest.approx(0.88220364)
    assert "plddt" not in summary

    # This fixture's token order is one Cα per residue, then three ligand atoms.
    cif = MMCIF2Dict(str(ROOT / candidate.structure_artifact.uri))
    atoms = list(
        zip(
            *(
                cif["_atom_site." + key]
                for key in ("label_asym_id", "label_atom_id", "label_comp_id", "type_symbol", "B_iso_or_equiv")
            ),
            strict=True,
        )
    )
    protein = [a for a in atoms if a[0:2] == ("A", "CA")]
    ligand = [a for a in atoms if a[0] == "B"]
    assert "".join(seq1(a[2]) for a in protein) == candidate.sequence_identity
    assert [a[3] for a in ligand] == ["C", "C", "O"]
    assert refs["plddt"].units == "fraction"
    with np.load(ROOT / refs["plddt"].uri, allow_pickle=False) as data:
        tokens = data["plddt"]
    assert tokens.shape == (36,)
    np.testing.assert_allclose(tokens * 100, [float(a[4]) for a in protein + ligand], atol=0.001)
    assert tokens.mean() == pytest.approx(summary["complex_plddt"])
    for name in ("pae", "pde"):
        assert refs[name].units == "angstrom"
        with np.load(ROOT / refs[name].uri, allow_pickle=False) as data:
            assert data[name].shape == (len(tokens), len(tokens))


def test_missing_and_modified_artifact(tmp_path):
    (tmp_path / "contract.json").write_bytes((ROOT / "contract.json").read_bytes())
    with pytest.raises(FileNotFoundError, match="Missing artifact"):
        load_verified_record(tmp_path)
    (tmp_path / "esmfold.pdb").write_bytes((ROOT / "esmfold.pdb").read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest mismatch"):
        load_verified_record(tmp_path)


def test_replay_rejects_external_paths(tmp_path):
    raw = json.loads((ROOT / "contract.json").read_bytes())
    raw["candidates"][0]["structure_artifact"]["uri"] = "../other.pdb"
    (tmp_path / "contract.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="within the fixture"):
        load_verified_record(tmp_path)
