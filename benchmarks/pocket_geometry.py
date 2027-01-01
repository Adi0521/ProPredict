"""Offline coordinate accuracy metrics for saved receptor and ligand coordinates.

All coordinates are in the same length unit (normally angstroms). The candidate is
aligned once to the reference using every backbone atom; ligand symmetry mappings
are evaluated after that fixed alignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

POCKET_RADIUS = 6.0


def reference_pocket_mask(
    heavy_atoms: tuple[np.ndarray, ...], ligand_xyz: np.ndarray, *, radius: float = POCKET_RADIUS
) -> np.ndarray:
    """Include the entire residue when any observed heavy atom is in range."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("expected a positive finite radius")
    ligand = _coordinates(ligand_xyz, "reference_ligand", (3,))
    return np.array(
        [np.any(np.sum((atoms[:, None, :] - ligand) ** 2, axis=-1) <= radius**2) for atoms in heavy_atoms],
        dtype=bool,
    )


@dataclass(frozen=True)
class GeometryMetrics:
    """Coordinate RMSDs after a single full-receptor backbone alignment."""

    pocket_rmsd: float
    ligand_rmsd: float
    receptor_rmsd: float


def _coordinates(value: object, name: str, shape_tail: tuple[int, ...]) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if array.ndim != len(shape_tail) + 1 or array.shape[1:] != shape_tail or array.shape[0] == 0:
        raise ValueError(f"{name} must have shape (N, {', '.join(map(str, shape_tail))}) with N > 0")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    return array


def _rmsd(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((first - second) ** 2, axis=-1))))


def measure_geometry(
    reference_backbone: object,
    candidate_backbone: object,
    reference_ligand: object,
    candidate_ligand: object,
    pocket_mask: object,
    mappings: Iterable[Iterable[int]],
) -> GeometryMetrics:
    """Measure pocket, ligand, and full receptor RMSD using static coordinates.

    Backbone arrays have shape ``(N, 4, 3)`` in ``N, CA, C, O`` order. Ligand
    arrays have shape ``(L, 3)`` and each mapping lists candidate indices in
    reference ligand order. The lowest ligand RMSD over the supplied mappings is
    reported. No fitting or coordinate modification is performed on the ligand.
    """
    ref_bb = _coordinates(reference_backbone, "reference_backbone", (4, 3))
    cand_bb = _coordinates(candidate_backbone, "candidate_backbone", (4, 3))
    if ref_bb.shape != cand_bb.shape:
        raise ValueError("reference_backbone and candidate_backbone must have the same shape")

    ref_ligand = _coordinates(reference_ligand, "reference_ligand", (3,))
    cand_ligand = _coordinates(candidate_ligand, "candidate_ligand", (3,))
    if ref_ligand.shape != cand_ligand.shape:
        raise ValueError("reference_ligand and candidate_ligand must have the same shape")

    mask = np.asarray(pocket_mask)
    if mask.dtype != np.bool_ or mask.shape != (len(ref_bb),) or not mask.any():
        raise ValueError("pocket_mask must be a nonempty boolean vector matching the backbone length")

    valid_mappings: list[np.ndarray] = []
    try:
        for mapping in mappings:
            items = list(mapping)
            if any(isinstance(i, (bool, np.bool_)) for i in items):
                raise ValueError("A boolean cannot identify an atom")
            indices = np.asarray(items)
            if indices.shape != (len(ref_ligand),) or not np.issubdtype(indices.dtype, np.integer):
                raise ValueError("each mapping must contain one integer index per reference ligand atom")
            indices = indices.astype(int, copy=False)
            if np.any(indices < 0) or np.any(indices >= len(cand_ligand)):
                raise ValueError("mapping indices must be in candidate ligand bounds")
            if len(np.unique(indices)) != len(indices):
                raise ValueError("each mapping must be a permutation without repeated indices")
            valid_mappings.append(indices)
    except TypeError as exc:
        raise ValueError("mappings must be an iterable of index permutations") from exc
    if not valid_mappings:
        raise ValueError("at least one ligand mapping is required")

    ref_flat = ref_bb.reshape(-1, 3)
    cand_flat = cand_bb.reshape(-1, 3)
    ref_center = ref_flat.mean(axis=0)
    cand_center = cand_flat.mean(axis=0)
    ref_centered = ref_flat - ref_center
    cand_centered = cand_flat - cand_center
    covariance = cand_centered.T @ ref_centered
    if np.linalg.matrix_rank(covariance) < 2:
        raise ValueError("Degenerate receptor fit")
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    aligned_bb = (cand_flat - cand_center) @ rotation + ref_center
    aligned_bb = aligned_bb.reshape(ref_bb.shape)
    aligned_ligand = (cand_ligand - cand_center) @ rotation + ref_center

    ligand_rmsd = min(_rmsd(ref_ligand, aligned_ligand[index]) for index in valid_mappings)
    return GeometryMetrics(
        pocket_rmsd=_rmsd(ref_bb[mask], aligned_bb[mask]),
        ligand_rmsd=ligand_rmsd,
        receptor_rmsd=_rmsd(ref_bb, aligned_bb),
    )
