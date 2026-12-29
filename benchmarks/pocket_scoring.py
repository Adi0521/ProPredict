"""Score previously published monomer captures against curated local references."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from posebusters import PoseBusters
from rdkit import Chem

from benchmarks.candidate_reference import OfflineReference
from benchmarks.candidate_replay import local_file
from benchmarks.offline_reader import OfflineEvaluation, RequestedIdentity, read_offline_capture
from benchmarks.pilot_replay import reconcile_offline_comparisons
from benchmarks.pocket_geometry import GeometryMetrics, measure_geometry
from benchmarks.pocket_ligand import match_ligand, reference_ligand
from benchmarks.pocket_receptor import Receptor, parse_receptor

PROFILE = "monomer-static-v1"
POCKET_RADIUS = 6.0
MAX_LIGAND_RMSD = 2.0
MAX_POCKET_RMSD = 1.5


@dataclass(frozen=True)
class PocketReport:
    evaluation: OfflineEvaluation
    scores: tuple["PocketScore", ...]
    reference_chain: str
    receptor_sha256: str
    ligand_sha256: str

    def as_dict(self) -> dict:
        return {
            "profile": PROFILE,
            "thresholds_angstrom": {
                "pocket_radius": POCKET_RADIUS,
                "max_ligand_rmsd": MAX_LIGAND_RMSD,
                "max_pocket_rmsd": MAX_POCKET_RMSD,
            },
            "run_id": self.evaluation.record.run_id,
            "system_id": self.evaluation.record.system_id,
            "reference_chain": self.reference_chain,
            "receptor_sha256": self.receptor_sha256,
            "ligand_sha256": self.ligand_sha256,
            "attempts": [asdict(a) for a in self.evaluation.attempts],
            "candidates": [asdict(c) for c in self.evaluation.candidates],
            "scores": [s.model_dump(mode="json") for s in self.scores],
        }


class PocketScore(OfflineReference):
    geometry: GeometryMetrics | None = None
    pocket_residues: int | None = None
    stereo_matches: bool | None = None
    validity: dict[str, bool | None] | None = None
    unresolved: str | None = None


def _pocket(reference: Receptor, ligand_xyz: np.ndarray) -> np.ndarray:
    mask = np.array(
        [
            np.any(np.sum((atoms[:, None, :] - ligand_xyz) ** 2, axis=-1) <= POCKET_RADIUS**2)
            for atoms in reference.heavy_atoms
        ]
    )
    if not mask.any():
        raise ValueError("No reference pocket within the specified radius")
    if any(mask[i] for i in reference.incomplete_sidechains):
        raise ValueError("Incomplete reference pocket sidechain")
    return mask


def _validity(ligand, receptor: Receptor) -> dict[str, bool | None]:
    # Use only static checks for the present protein and ligand. Never run
    # energy_ratio, which builds a conformer ensemble, or an independent fit.
    checks = PoseBusters(config="dock")
    checks.config["modules"] = [
        m
        for m in checks.config["modules"]
        if m["function"] != "energy_ratio" and not m["name"].endswith(("cofactors", "waters"))
    ]
    protein = Chem.MolFromPDBBlock(receptor.pdb_block, sanitize=False, proximityBonding=False)
    if protein is None or protein.GetNumAtoms() != sum(map(len, receptor.heavy_atoms)):
        raise ValueError("Incomplete validity receptor")
    table = checks.bust(mol_pred=ligand, mol_cond=protein)
    if table.shape != (1, 14) or not table.columns.is_unique:
        raise ValueError("Unexpected PoseBusters report")
    return {key: bool(v) if isinstance(v, (bool, np.bool_)) else None for key, v in table.iloc[0].items()}


def _score(key, data, request, reference, ligand, mask) -> PocketScore:
    stage = "candidate_receptor"
    details = {"pocket_residues": int(mask.sum())}
    try:
        candidate = parse_receptor(
            data, candidate=True, chain_id=request.assembly_identity, sequence=request.sequence_identity
        )
        if any(mask[i] for i in candidate.incomplete_sidechains):
            raise ValueError("Incomplete candidate pocket sidechain")
        stage = "ligand_mapping"
        match = match_ligand(ligand, candidate.ligand_atoms)
        details["stereo_matches"] = match.stereo_matches
        stage = "geometry"
        geometry = measure_geometry(
            reference.backbone,
            candidate.backbone,
            ligand.GetConformer().GetPositions(),
            match.candidate.GetConformer().GetPositions(),
            mask,
            match.symmetries,
        )
        details["geometry"] = geometry
        stage = "validity"
        validity = _validity(match.candidate, candidate)
        details["validity"] = validity
        if (
            not validity
            or None in validity.values()
            or not validity.get("mol_pred_loaded")
            or not validity.get("mol_cond_loaded")
        ):
            raise ValueError("Incomplete validity checks")
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return PocketScore(**key, **details, reference_label=None, unresolved=f"{stage}: {exc}")
    passed = (
        match.stereo_matches
        and all(validity.values())
        and geometry.ligand_rmsd <= MAX_LIGAND_RMSD
        and geometry.pocket_rmsd <= MAX_POCKET_RMSD
    )
    return PocketScore(**key, **details, reference_label=passed)


def prepare_reference(
    request: RequestedIdentity, receptor_pdb: bytes, ligand_sdf: bytes, reference_chain: str
) -> tuple[Receptor, Chem.Mol, np.ndarray]:
    """Check the reference using only the original request and offline data."""
    if not request.ligand_identity or len(request.assembly_identity) != 1:
        raise ValueError("Scoring requires a monomer and one ligand")
    reference = parse_receptor(
        receptor_pdb, candidate=False, chain_id=reference_chain, sequence=request.sequence_identity
    )
    ligand = reference_ligand(ligand_sdf, request.ligand_identity)
    mask = _pocket(reference, ligand.GetConformer().GetPositions())
    return reference, ligand, mask


def score_capture(
    directory: Path,
    *,
    system_id: str,
    receptor_pdb: bytes,
    ligand_sdf: bytes,
    reference_chain: str,
    request: RequestedIdentity | dict | None = None,
) -> PocketReport:
    """Bind a separate local reference to a verified system. Never call a backend."""
    root = directory.resolve()
    if request is None:
        request = RequestedIdentity.model_validate_json(local_file(root, "request.json").read_bytes())
    request = RequestedIdentity.model_validate(request)
    bank = read_offline_capture(root, request=request)
    if system_id != bank.record.system_id:
        raise ValueError("Wrong reference system")
    try:
        reference, ligand, mask = prepare_reference(request, receptor_pdb, ligand_sdf, reference_chain)
        problem = None
    except (ValueError, RuntimeError) as exc:
        problem = f"reference: {exc}"

    by_id = {c.candidate_id: c for c in bank.record.candidates}
    scores = []
    for row in bank.candidates:
        if not row.eligible:
            continue
        key = dict(system_id=system_id, candidate_id=row.candidate_id, structure_hash=row.structure_hash)
        if problem:
            scores.append(PocketScore(**key, reference_label=None, unresolved=problem))
            continue
        artifact = by_id[row.candidate_id].structure_artifact
        data = local_file(root, artifact.uri).read_bytes()
        artifact.verify_bytes(data)
        scores.append(_score(key, data, request, reference, ligand, mask))
    joined = read_offline_capture(root, tuple(scores), request=request)
    reconcile_offline_comparisons({"original": bank, "scored": joined})
    return PocketReport(
        joined,
        tuple(scores),
        reference_chain,
        hashlib.sha256(receptor_pdb).hexdigest(),
        hashlib.sha256(ligand_sdf).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, nargs="?")
    parser.add_argument("--system-id")
    parser.add_argument(
        "--reference-only", action="store_true", help="Check input files before collecting any captures"
    )
    parser.add_argument("--request", type=Path, help="Original identity JSON if absent in the capture")
    parser.add_argument("--receptor", type=Path, required=True)
    parser.add_argument("--ligand", type=Path, required=True)
    parser.add_argument("--reference-chain", required=True)
    args = parser.parse_args()
    if args.reference_only:
        if args.capture or args.system_id or not args.request:
            parser.error("--reference-only needs --request and no capture or system ID")
    elif not args.capture or not args.system_id:
        parser.error("provide a capture and --system-id, or use --reference-only")
    request = RequestedIdentity.model_validate_json(args.request.read_bytes()) if args.request else None
    receptor = args.receptor.read_bytes()
    ligand = args.ligand.read_bytes()
    if args.reference_only:
        try:
            _, _, mask = prepare_reference(request, receptor, ligand, args.reference_chain)
        except (ValueError, RuntimeError) as exc:
            print(json.dumps({"profile": PROFILE, "reference_readable": False, "reason": str(exc)}))
            raise SystemExit(1) from exc
        print(json.dumps({"profile": PROFILE, "reference_readable": True, "pocket_residues": int(mask.sum())}))
        return
    report = score_capture(
        args.capture,
        system_id=args.system_id,
        receptor_pdb=receptor,
        ligand_sdf=ligand,
        reference_chain=args.reference_chain,
        request=request,
    )
    print(json.dumps(report.as_dict(), default=str, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
