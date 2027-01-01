import numpy as np
import pytest

from benchmarks.pocket_geometry import GeometryMetrics, measure_geometry


def _fixture():
    rng = np.random.default_rng(7)
    backbone = rng.normal(size=(5, 4, 3))
    ligand = np.array([[0.2, 0.4, 1.1], [1.5, -0.2, 0.3], [-0.8, 1.3, 0.6]])
    return backbone, ligand


def _transform(points):
    angle = 0.7
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    return points @ rotation.T + np.array([4.0, -3.0, 2.0])


def test_rigid_motion_is_removed_by_one_receptor_fit():
    backbone, ligand = _fixture()
    result = measure_geometry(backbone, _transform(backbone), ligand, _transform(ligand), [True] * 5, [[0, 1, 2]])
    assert isinstance(result, GeometryMetrics)
    assert result.receptor_rmsd == pytest.approx(0, abs=1e-12)
    assert result.pocket_rmsd == pytest.approx(0, abs=1e-12)
    assert result.ligand_rmsd == pytest.approx(0, abs=1e-12)


def test_local_pocket_and_ligand_displacement_are_reported():
    backbone, ligand = _fixture()
    moved_backbone = backbone.copy()
    moved_backbone[0] += np.array([1.0, 0.0, 0.0])
    moved_ligand = ligand + np.array([0.0, 0.0, 1.5])
    result = measure_geometry(
        backbone, moved_backbone, ligand, moved_ligand, [True, False, False, False, False], [[0, 1, 2]]
    )
    assert result.pocket_rmsd > 0
    assert result.receptor_rmsd > 0
    assert result.ligand_rmsd > 1.0


def test_uses_best_permitted_ligand_symmetry():
    backbone, ligand = _fixture()
    permuted = ligand[[1, 0, 2]]
    result = measure_geometry(backbone, backbone, ligand, permuted, [True] * 5, [[0, 1, 2], [1, 0, 2]])
    assert result.ligand_rmsd == pytest.approx(0)


@pytest.mark.parametrize(
    "changes",
    [
        {"reference_backbone": np.zeros((5, 4, 3))},
        {"reference_backbone": np.full((5, 4, 3), np.nan)},
        {"candidate_backbone": np.zeros((4, 4, 3))},
        {"reference_ligand": np.ones((0, 3))},
        {"candidate_ligand": np.ones((2, 3))},
        {"pocket_mask": [True, False]},
        {"pocket_mask": [False] * 5},
        {"mappings": []},
        {"mappings": [[0, 0, 2]]},
        {"mappings": [[0, 1, 9]]},
        {"mappings": [[0, 1]]},
    ],
)
def test_rejects_malformed_or_degenerate_inputs(changes):
    backbone, ligand = _fixture()
    args = {
        "reference_backbone": backbone,
        "candidate_backbone": backbone,
        "reference_ligand": ligand,
        "candidate_ligand": ligand,
        "pocket_mask": [True] * len(backbone),
        "mappings": [[0, 1, 2]],
    }
    args.update(changes)
    with pytest.raises(ValueError):
        measure_geometry(**args)


def test_linear_ligand_does_not_constrain_the_fit():
    backbone, ligand = _fixture()
    ligand = ligand[:2]
    result = measure_geometry(backbone, backbone, ligand, ligand + [0, 0, 3], [True] * 5, [[0, 1]])
    assert result.ligand_rmsd == pytest.approx(3)


def test_mirror_image_cannot_be_fitted_by_reflection():
    backbone, ligand = _fixture()
    result = measure_geometry(backbone, -backbone, ligand, -ligand, [True] * 5, [[0, 1, 2]])
    assert result.receptor_rmsd > 0.1
