"""Exercise the existing HTTP interface without a broker, cloud worker or persistent database."""

import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api import main
from models import database
from models.candidate_contract import CandidateContract
from models.schemas import PredictionResponse


@pytest.fixture
def client(monkeypatch):
    # Both lifespan initialization and request sessions must use the same temporary database.
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=engine))
    try:
        with TestClient(main.app) as http:
            yield http
    finally:
        engine.dispose()


def test_internal_contract_stays_out_of_openapi(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    assert CandidateContract.__name__ not in schemas
    assert {
        "PredictionRequest",
        "PredictionResponse",
        "JobStatus",
        "StructurePrediction",
        "PostProcessingResult",
    } <= schemas.keys()
    for name in ("PredictionRequest", "PredictionResponse", "StructurePrediction", "PostProcessingResult"):
        assert (
            schemas[name]["properties"]
            .keys()
            .isdisjoint({"candidate_contract", "schema_version", "attempt_id", "candidate_id", "decision_id"})
        )


@pytest.mark.parametrize("use_modal", [False, True], ids=["celery", "modal"])
@pytest.mark.parametrize("decision", ["accept", "refine", "escalate"])
def test_legacy_prediction_round_trip(client, monkeypatch, use_modal, decision):
    # Older worker payloads omit backend_version, affinity and all contract metadata.
    prediction = {
        "structure_pdb": "REMARK legacy prediction\nEND\n",
        "plddt_scores": [80.0],
        "mean_plddt": 80.0,
        "seed": 0,
    }
    payload = {"sequence": "A", "run_id": "legacy-job"}
    result = {
        **payload,
        "status": "completed",
        "created_at": "2026-01-01T00:00:00",
        "predictions": [prediction],
        "ensemble_result": prediction,
        "post_processing": {"decision": decision, "num_clashes": 0, "score": 80.0},
        "simulation_pdb": "REMARK legacy simulation\nEND\n",
    }
    monkeypatch.setattr(main, "MODAL_ENABLED", use_modal)
    worker = Mock()
    if use_modal:
        worker.spawn.return_value.object_id = "test-call"
        monkeypatch.setattr(main, "_modal_predict", worker, raising=False)
        modal = Mock()
        modal.functions.FunctionCall.from_id.return_value.get.return_value = result
        monkeypatch.setattr(main, "modal", modal, raising=False)
    else:
        worker.AsyncResult.return_value = Mock(state="SUCCESS", result=result, info={})
        monkeypatch.setattr(main, "predict_protein_structure", worker, raising=False)

    submitted = client.post("/predict", json=payload)
    assert submitted.status_code == 200
    assert submitted.json()["status"] == "pending"
    assert submitted.json()["run_id"] == payload["run_id"]
    path = "/predict/legacy-job"
    status = client.get(path + "/status").json()
    assert (status["status"], status["progress_percent"]) == ("completed", 100)
    response = client.get(path)
    assert response.status_code == 200
    assert response.json()["post_processing"]["decision"] == decision
    assert response.json()["ensemble_result"]["structure_pdb"] == prediction["structure_pdb"]
    with database.SessionLocal() as db:
        row = db.get(database.Job, payload["run_id"])
        assert row.status == "completed"
        assert json.loads(row.result_json) == result
        assert PredictionResponse.model_validate_json(row.result_json).model_dump(mode="json") == response.json()

    if use_modal:
        # Cached Modal downloads should read the persisted result even if the call expires.
        modal.functions.FunctionCall.from_id.side_effect = AssertionError("unexpected worker lookup")
    for suffix, expected in [("/pdb", prediction["structure_pdb"]), ("/simulation-pdb", result["simulation_pdb"])]:
        download = client.get(path + suffix)
        assert download.status_code == 200
        assert download.headers["content-type"].startswith("chemical/x-pdb")
        assert download.text == expected
