"""Offline audit of deposited evidence for PLINDER. Never writes the pilot manifest."""

from __future__ import annotations

import argparse
import gzip
import math
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Polypeptide import is_aa
from rdkit import Chem

from benchmarks.deposit_coverage import coverage
from benchmarks.plinder_queue import load_queue, review_routes
from benchmarks.pocket_geometry import POCKET_RADIUS, reference_pocket_mask
from benchmarks.pocket_receptor import _BACKBONE, _WATER_NAMES
from benchmarks.reference_tiers import _BLOCK, _REVIEW, _UNCERTAIN


def _read_source(path: Path):
    with gzip.open(path, "rt") as stream:
        return MMCIF2Dict(stream)


def _assembly(cif, assembly, chain, ligand):
    """Only compare coordinates covered by the same single assembly operation."""
    ops = defaultdict(set)
    fields = ("assembly_id", "oper_expression", "asym_id_list")
    for key, operation, members in zip(*(cif["_pdbx_struct_assembly_gen." + k] for k in fields), strict=True):
        if key == assembly:
            for member in members.split(","):
                ops[member.strip()].add(operation)
    if len(ops.get(chain, ())) != 1 or ops[chain] != ops.get(ligand):
        raise ValueError("assembly_correspondence")
    if not re.fullmatch(r"[0-9]+|\([0-9]+\)", next(iter(ops[chain]))) or any(v != ops[chain] for v in ops.values()):
        raise ValueError("assembly_operations")
    return set(ops)


def _ligand_matches(sdf, atoms, *, tolerance=0.002):
    """Compare elements and saved coordinates only. Retain ties and omissions as unmatched."""
    mol = Chem.MolFromMolBlock(sdf.decode(), sanitize=False, removeHs=False)
    if mol is None or not mol.GetConformer().Is3D():
        raise ValueError("ligand_file")
    xyz, used = [], set()
    for atom, point in zip(mol.GetAtoms(), mol.GetConformer().GetPositions(), strict=True):
        if atom.GetAtomicNum() == 1:
            continue
        xyz.append(point)
        matches = [
            i
            for i, (element, position) in enumerate(atoms)
            if element == atom.GetSymbol().upper() and np.max(np.abs(point - position)) <= tolerance
        ]
        if len(matches) == 1:
            used.add(matches[0])
    if not xyz:
        raise ValueError("ligand_empty")
    return np.array(xyz), len(used)


def _evidence(cif, row, sdf, *, policy=None):
    radius = policy.pocket_radius if policy else POCKET_RADIUS
    if len(row.system_protein_chains_asym_id) != 1:
        raise ValueError("instance_mismatch")
    chain = row.system_protein_chains_asym_id[0]
    if chain.count(".") != 1:
        raise ValueError("instance_mismatch")
    expected = f"{row.entry_pdb_id}__{row.system_biounit_id}__{chain}__{row.ligand_instance}.{row.ligand_asym_id}"
    if expected != row.system_id or chain.split(".")[0] != str(row.ligand_instance):
        raise ValueError("instance_mismatch")
    asym = chain.split(".")[1]
    ligand = row.ligand_asym_id
    if set(cif["_pdbx_poly_seq_scheme.asym_id"]) != {asym} or set(cif["_atom_site.pdbx_PDB_model_num"]) != {"1"}:
        raise ValueError("model_or_chain")
    members = _assembly(cif, row.system_biounit_id, asym, ligand)
    counts = coverage(cif)
    if counts["declared_positions"] != row.chain_length:
        raise ValueError("length_mismatch")
    columns = "label_asym_id label_seq_id label_comp_id label_atom_id type_symbol label_alt_id occupancy Cartn_x Cartn_y Cartn_z auth_seq_id pdbx_PDB_ins_code"
    residues = defaultdict(list)
    extra, ligand_atoms = [], []
    auth = {}
    seen = set()
    ligand_ids = set()
    flags = dict.fromkeys(
        (
            "incomplete_backbone",
            "nonstandard_residue",
            "pocket_partial",
            "backbone_partial",
            "zero_occupancy",
            "alternate_location",
            "pocket_hetero",
            "numbering_gap",
            "insertion_code",
            "distant_sidechain_partial",
            "extra_hetero",
            "hydrogen_only_hetero",
        ),
        False,
    )
    ligand_alt = ligand_partial = False
    for label, index, comp, atom, element, alt, occ, x, y, z, number, ins in zip(
        *(cif["_atom_site." + k] for k in columns.split()), strict=True
    ):
        if label not in members or comp in _WATER_NAMES or element.upper() in {"H", "D"}:
            continue
        pos = (float(x), float(y), float(z))
        if not all(map(math.isfinite, pos)) or not 0 <= float(occ) <= 1:
            raise ValueError("invalid_atom_site")
        partial = float(occ) != 1
        alternate = alt not in {".", "?"}
        if label == asym:
            identity = (index, atom, alt)
            if identity in seen:
                raise ValueError("duplicate_position")
            seen.add(identity)
            flags["nonstandard_residue"] |= not is_aa(comp, standard=True)
            flags["alternate_location"] |= alternate
            flags["zero_occupancy"] |= float(occ) == 0
            flags["insertion_code"] |= ins not in {".", "?"}
            auth[int(index)] = int(number)
            residues[index].append((atom, partial, pos))
        elif label == ligand:
            ligand_atoms.append((element.upper(), pos))
            ligand_ids.add(comp)
            ligand_alt |= alternate
            ligand_partial |= partial
        else:
            extra.append(pos)
    if not residues or not ligand_atoms or ligand_ids != {row.ligand_ccd_code}:
        raise ValueError("component_correspondence")
    xyz, matched = _ligand_matches(sdf, ligand_atoms, tolerance=policy.coordinate_tolerance if policy else 0.002)
    if len(xyz) != row.ligand_num_heavy_atoms or (len(ligand_atoms) != len(xyz) and not ligand_alt):
        raise ValueError("ligand_atom_count")
    numbers = [auth[i] for i in sorted(auth)]
    flags["numbering_gap"] = any(b != a + 1 for a, b in zip(numbers, numbers[1:], strict=False))
    mask = reference_pocket_mask(
        tuple(np.array([p for _, _, p in atoms]) for atoms in residues.values()), xyz, radius=radius
    )
    if not mask.any():
        raise ValueError("empty_pocket")
    for near, atoms in zip(mask.tolist(), residues.values(), strict=True):
        flags["incomplete_backbone"] |= not set(_BACKBONE).issubset(a for a, _, _ in atoms)
        for atom, partial, _ in atoms:
            if partial:
                flags["pocket_partial"] |= near
                flags["backbone_partial"] |= atom in _BACKBONE
                flags["distant_sidechain_partial"] |= not near and atom not in _BACKBONE
    flags["extra_hetero"] = bool(extra)
    flags["pocket_hetero"] = bool(extra) and bool(reference_pocket_mask((np.asarray(extra),), xyz, radius=radius)[0])
    measurements = dict(
        **counts, ligand_alt=ligand_alt, ligand_partial=ligand_partial, ligand_atoms=len(xyz), ligand_matched=matched
    )
    return flags, measurements, xyz


def source_reasons(flags, counts, *, policy=None):
    """Evaluate only the conditions observable before a processed receptor exists."""
    blocked = [k for k in (policy.blocked_flags if policy else _BLOCK) if flags[k]]
    uncertain = [k for k in (policy.sensitivity_flags if policy else _UNCERTAIN) if flags[k]]
    notes = [k for k in (policy.review_flags if policy else _REVIEW) if flags[k]]
    if counts["zero_only"]:
        blocked.append("zero_only")
    if counts["ligand_matched"] != counts["ligand_atoms"]:
        blocked.append("ligand_incomplete")
    uncertain.extend(k for k in ("ligand_partial", "ligand_alt", "internal_missing") if counts[k])
    if counts["terminal_missing"]:
        notes.append("terminal_missing")
    return blocked, uncertain, notes


def assess(row, root, *, exact_revision: bool = False):
    """Check the pinned entry and revision. The historical control also requires major one."""
    if not isinstance(exact_revision, bool):
        raise ValueError("exact_revision must be a bool")
    source, sdf = source_paths(row, root)
    return assess_files(row, source, sdf, exact_revision=exact_revision)[0]


def source_paths(row, root):
    major = int(row.source_mmcif_major_revision)
    minor = int(row.source_mmcif_minor_revision)
    entry = row.entry_pdb_id
    if not re.fullmatch("[a-z0-9]{4}", entry) or not re.fullmatch("[a-zA-Z0-9]+", row.ligand_asym_id):
        raise ValueError("invalid source identifier")
    if major < 1 or minor < 0 or major != row.source_mmcif_major_revision or minor != row.source_mmcif_minor_revision:
        raise ValueError("invalid source revision")
    filename = f"pdb_0000{entry}_xyz_v{major}-{minor}.cif.gz"
    source = root / "plinder-deposits" / filename
    sdf = root / "plinder-sdf" / f"{entry}_{row.ligand_asym_id}.sdf"
    return source, sdf


def assess_files(row, source, sdf, *, exact_revision, policy=None):
    """Return source disposition and the parsed deposit for any follow-up checks."""
    major = row.source_mmcif_major_revision
    minor = row.source_mmcif_minor_revision
    entry = row.entry_pdb_id
    base = dict(
        system_id=row.system_id,
        entry_pdb_id=entry,
        chain_length=row.chain_length,
        ligand_atoms=int(row.ligand_num_heavy_atoms),
        major=major,
        minor=minor,
    )

    def pending(reason):
        return dict(
            **base, source_tier="unresolved", blocking_reasons=reason, sensitivity_reasons="", review_notes=""
        ), None

    if not source.is_file():
        return pending("missing_revision")
    cif = _read_source(source)
    if (
        cif["_entry.id"] != [entry.upper()]
        or int(cif["_pdbx_audit_revision_history.major_revision"][-1]) != major
        or int(cif["_pdbx_audit_revision_history.minor_revision"][-1]) != minor
    ):
        return pending("revision_mismatch")
    if major != 1 and not exact_revision:
        return pending("different_major_revision")
    if not sdf.is_file():
        return pending("missing_ligand_file")
    try:
        flags, counts, _ = _evidence(cif, row, sdf.read_bytes(), policy=policy)
    except ValueError as exc:
        return pending(str(exc))
    blocked, uncertain, notes = source_reasons(flags, counts, policy=policy)
    return dict(
        **base,
        source_tier="unresolved" if blocked else "sensitivity_review" if uncertain else "primary_review",
        blocking_reasons="|".join(blocked),
        sensitivity_reasons="|".join(uncertain),
        review_notes="|".join(notes),
    ), cif


def load_records(root: Path, *, revised: bool = False) -> pd.DataFrame:
    sources = root / "sources"
    if revised:
        routes = review_routes(sources)
        queue = routes[routes.route == "source_review"]
    else:
        queue = load_queue(sources)
    identities = pd.read_parquet(
        sources / "annotation_identity.parquet",
        columns=[
            "system_id",
            "ligand_asym_id",
            "ligand_ccd_code",
            "system_protein_chains_asym_id",
            "system_biounit_id",
            "ligand_instance",
        ],
    )
    selected = identities[identities.system_id.isin(queue.system_id)]
    joined = queue.merge(selected, on="system_id", how="left", validate="one_to_one")
    if joined.isna().any().any():
        raise ValueError("missing PLINDER review metadata")
    return joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Local snapshot directory containing sources, plinder-deposits and plinder-sdf"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--revised", action="store_true", help="Use the revised source queue and exact pinned revisions. Exclude holds."
    )
    parser.add_argument(
        "--revision-policy",
        choices=("historical", "pinned", "pinned-later-only"),
        default=None,
        help="Require major one, assess every exact revision, or replay only the later-major subset.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.revised and args.revision_policy is not None:
        parser.error("--revised already selects the pinned policy")
    records = load_records(args.root, revised=args.revised)
    if args.revision_policy == "pinned-later-only":
        records = records[records.source_mmcif_major_revision > 1]
    rows = [SimpleNamespace(**data) for data in records.to_dict("records")]
    pinned = args.revised or args.revision_policy in ("pinned", "pinned-later-only")
    run = partial(assess, root=args.root, exact_revision=pinned)
    if args.workers == 1:
        results = [run(row) for row in rows]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run, rows, chunksize=8))
    pd.DataFrame(results).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
