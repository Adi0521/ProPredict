"""Exercise the current fixed runtime path twice with a changing offline label."""

import json
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import pytest

from benchmarks.candidate_reference import OfflineReference
from models.candidate_contract import CandidateContract
from models.schemas import StructurePrediction

ROOT = Path(__file__).parent / "fixtures" / "candidate_contract"


@pytest.fixture
def record():
    # Discard the saved decision so replay must make a fresh selection.
    raw = json.loads((ROOT / "contract.json").read_bytes())
    return CandidateContract(**{**raw, "decisions": []})


def test_runtime_decision_independent_of_offline_label(record, tmp_path, monkeypatch):
    from orchestrator import scoring, tasks

    # The legacy runtime has no candidate IDs. Associate the two distinct mock
    # producers with IDs before running, independently of the offline label.
    by_model = dict(zip(("esmfold", "boltz2"), record.candidates, strict=True))

    def prediction(model):
        candidate = by_model[model]
        raw = (ROOT / candidate.structure_artifact.uri).read_bytes()
        candidate.structure_artifact.verify_bytes(raw)
        (confidence,) = candidate.confidence_artifacts
        scores = (ROOT / confidence.uri).read_bytes()
        confidence.verify_bytes(scores)
        value = json.loads(scores)["value"] * 100
        # Opaque fixture bytes pass through unchanged. Geometry tools are mocked.
        return StructurePrediction(
            structure_pdb=raw.decode(), model_name=model, seed=0, plddt_scores=[value], mean_plddt=value
        )

    cache = Mock()
    cache.get.return_value = None
    monkeypatch.setattr(tasks, "_get_redis", lambda: cache)
    for flag in ("AGENT_ENABLED", "ROSETTAFOLD_ENABLED", "OPENFOLD_ENABLED", "GROMACS_ENABLED", "OPENMM_ENABLED"):
        monkeypatch.setattr(tasks, flag, False)
    monkeypatch.setattr(tasks, "BOLTZ_ENABLED", True)
    monkeypatch.setattr(tasks, "ENSEMBLE_NUM_SEEDS", 1)
    monkeypatch.setattr(tasks, "REFINEMENT_MAX_ITERATIONS", 0)
    monkeypatch.setattr(tasks, "random", Mock(randint=Mock(return_value=0)))
    monkeypatch.setattr(tasks, "align_and_compare_structures", lambda _: {})
    monkeypatch.setattr(scoring, "count_clashes", lambda _: 0)
    monkeypatch.setattr(scoring, "PLDDT_ACCEPT_THRESHOLD", 75)
    esm = Mock(return_value=prediction("esmfold"))
    boltz = Mock(return_value=prediction("boltz2"))
    monkeypatch.setattr(tasks, "call_esmfold_api", esm)
    monkeypatch.setattr(tasks, "call_boltz", boltz)

    request = json.dumps({"run_id": record.run_id, "sequence": "A", "context": {"ligands": [{"name": "ligand-A"}]}})
    sidecar = tmp_path / "reference.json"
    decisions = []
    labels = []
    for label in (True, False):
        # Both candidates have rows. Changing the label cannot name the winner.
        rows = [
            dict(
                system_id=record.system_id,
                candidate_id=str(c.candidate_id),
                structure_hash=c.structure_hash,
                reference_label=label if c == record.candidates[0] else None,
            )
            for c in record.candidates
        ]
        sidecar.write_text(json.dumps(rows))
        result = tasks._run_prediction_core(json.loads(request))
        assert result["status"] == "completed"
        winner = result["ensemble_result"]
        selected_id = by_model[winner["model_name"]].candidate_id
        decisions.append((selected_id, winner, result["post_processing"]))
        refs = [OfflineReference.model_validate(row) for row in json.loads(sidecar.read_bytes())]
        (ref,) = [r for r in refs if r.candidate_id == selected_id]
        labels.append(ref.label_for(record, selected_id, winner["structure_pdb"].encode()))

    assert esm.call_count == boltz.call_count == 2
    assert esm.call_args_list[0] == esm.call_args_list[1]
    assert boltz.call_args_list[0] == boltz.call_args_list[1]
    assert decisions[0] == decisions[1]
    assert decisions[0][2]["decision"] == "accept"
    assert labels == [True, False]


@pytest.mark.parametrize("field", ["system_id", "candidate_id", "structure_hash", "structure_bytes"])
def test_reference_join_rejects_mismatch(record, field):
    candidate = record.candidates[0]
    raw = (ROOT / candidate.structure_artifact.uri).read_bytes()
    row = dict(
        system_id=record.system_id,
        candidate_id=candidate.candidate_id,
        structure_hash=candidate.structure_hash,
        reference_label=None,
    )
    assert OfflineReference(**row).label_for(record, candidate.candidate_id, raw) is None
    if field == "structure_bytes":
        raw += b" "
    else:
        row[field] = {"system_id": "other", "candidate_id": UUID(int=1), "structure_hash": "f" * 64}[field]
    with pytest.raises(ValueError):
        OfflineReference(**row).label_for(record, candidate.candidate_id, raw)
