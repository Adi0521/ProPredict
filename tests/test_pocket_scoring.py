"""Static software controls. No accuracy claim or independent experimental label."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("posebusters")
from rdkit import Chem  # noqa: E402

from benchmarks import pocket_scoring as scoring  # noqa: E402
from benchmarks.pocket_receptor import parse_receptor  # noqa: E402

BANK = Path(__file__).parent / "fixtures" / "candidate_contract" / "recorded"


def controls(offset=0):
    request = json.loads((BANK / "request.json").read_bytes())
    candidate = parse_receptor(
        (BANK / "input_model_0.cif").read_bytes(), candidate=True, chain_id="A", sequence=request["sequence_identity"]
    )
    # Re-encode the stored coordinates as positive and displaced test controls.
    mol = Chem.MolFromSmiles(request["ligand_identity"])
    coord = Chem.Conformer(len(candidate.ligand_atoms))
    for i, (_, _, xyz) in enumerate(candidate.ligand_atoms):
        coord.SetAtomPosition(i, (xyz + [0, 0, offset]).tolist())
    mol.AddConformer(coord)
    return dict(
        system_id="demo-33",
        reference_chain="A",
        receptor_pdb=candidate.pdb_block.encode(),
        ligand_sdf=Chem.MolToMolBlock(mol).encode(),
    )


@pytest.mark.parametrize("offset, passed", [(0, True), (3, False)])
def test_saved_bank_preserves_all_attempts_and_scores_only_eligible(offset, passed):
    report = scoring.score_capture(BANK, **controls(offset))
    (score,) = report.scores
    assert score.reference_label is passed
    assert score.geometry.ligand_rmsd == pytest.approx(offset, abs=0.001)
    assert score.geometry.pocket_rmsd < 0.001
    assert score.pocket_residues > 0
    assert len(score.validity) == 14 and all(score.validity.values())
    assert len(report.evaluation.attempts) == 3
    assert any(row.status.value == "failed" for row in report.evaluation.attempts)
    before, after = report.evaluation.candidates
    assert not before.eligible and before.reference_label is None
    assert after.eligible and after.reference_label is passed
    assert after.structure_hash == score.structure_hash


def test_reference_only_pocket_uses_sidechains_and_includes_boundary():
    receptor = scoring.Receptor(
        backbone=np.zeros((2, 4, 3)),
        heavy_atoms=(np.array([[20, 0, 0], [6, 0, 0]]), np.array([[6.01, 0, 0]])),
        pdb_block="",
        ligand_atoms=(),
    )
    assert scoring._pocket(receptor, np.zeros((1, 3))).tolist() == [True, False]


@pytest.mark.parametrize("issue", ["no_pocket", "missing_ligand", "wrong_chain"])
def test_unusable_reference_is_null(issue):
    params = controls(100 if issue == "no_pocket" else 0)
    if issue == "missing_ligand":
        params["ligand_sdf"] = b""
    if issue == "wrong_chain":
        params["reference_chain"] = "Q"
    result = scoring.score_capture(BANK, **params)
    assert result.scores[0].unresolved.startswith("reference:")
    assert result.scores[0].reference_label is None
    assert result.evaluation.unresolved_reason == "no_resolved_labels"
    assert result.evaluation.candidates[-1].reasons == ("null_label",)


@pytest.mark.parametrize("check, expected", [(False, False), (None, None)])
def test_invalid_and_incomplete_validity_are_distinct(monkeypatch, check, expected):
    original = scoring._validity

    def stub(*args):
        return {**original(*args), "bond_lengths": check}

    monkeypatch.setattr(scoring, "_validity", stub)
    score = scoring.score_capture(BANK, **controls()).scores[0]
    assert score.geometry is not None
    assert score.reference_label is expected
    assert bool(score.unresolved) == (check is None)


def test_mapping_failure_keeps_candidate_in_bank(monkeypatch):
    def ambiguous(*args):
        raise ValueError("Ambiguous ligand correspondence")

    monkeypatch.setattr(scoring, "match_ligand", ambiguous)
    result = scoring.score_capture(BANK, **controls())
    assert result.scores[0].reference_label is None
    assert result.scores[0].unresolved.startswith("ligand_mapping:")
    assert len(result.evaluation.candidates) == 2


def test_wrong_system_or_modified_evidence_cannot_be_scored(tmp_path):
    params = controls()
    with pytest.raises(ValueError, match="Wrong reference system"):
        scoring.score_capture(BANK, **{**params, "system_id": "wrong"})
    copy = tmp_path / "bank"
    shutil.copytree(BANK, copy)
    (copy / "input_model_0.cif").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        scoring.score_capture(copy, **params)


def test_cli_records_reference_digests_and_component_checks(tmp_path, monkeypatch, capsys):
    params = controls()
    receptor = tmp_path / "protein.pdb"
    ligand = tmp_path / "ligand.sdf"
    receptor.write_bytes(params["receptor_pdb"])
    ligand.write_bytes(params["ligand_sdf"])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score",
            str(BANK),
            "--system-id",
            "demo-33",
            "--receptor",
            str(receptor),
            "--ligand",
            str(ligand),
            "--reference-chain",
            "A",
        ],
    )
    scoring.main()
    report = json.loads(capsys.readouterr().out)
    assert len(report["ligand_sha256"]) == len(report["receptor_sha256"]) == 64
    assert report["scores"][0]["reference_label"] is True
    assert report["candidates"][1]["candidate_id"] == report["scores"][0]["candidate_id"]


def test_missing_reference_sidechains_cannot_receive_a_pass():
    params = controls()
    data = params["receptor_pdb"]
    params["receptor_pdb"] = b"".join(line for line in data.splitlines(keepends=True) if line[12:16].strip() != b"CB")
    score = scoring.score_capture(BANK, **params).scores[0]
    assert score.reference_label is None
    assert "sidechain" in score.unresolved


@pytest.mark.parametrize("offset, readable", [(0, True), (100, False)])
def test_reference_preflight_never_reads_candidate_bank(tmp_path, monkeypatch, capsys, offset, readable):
    params = controls(offset)
    receptor, ligand = tmp_path / "protein.pdb", tmp_path / "ligand.sdf"
    receptor.write_bytes(params["receptor_pdb"])
    ligand.write_bytes(params["ligand_sdf"])
    monkeypatch.setattr(scoring, "read_offline_capture", lambda *args, **kwargs: pytest.fail("read a capture"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score",
            "--reference-only",
            "--request",
            str(BANK / "request.json"),
            "--receptor",
            str(receptor),
            "--ligand",
            str(ligand),
            "--reference-chain",
            "A",
        ],
    )
    if readable:
        scoring.main()
    else:
        with pytest.raises(SystemExit) as error:
            scoring.main()
        assert error.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["reference_readable"] is readable
    assert ("reason" in report) != readable
    assert "reference_label" not in report
