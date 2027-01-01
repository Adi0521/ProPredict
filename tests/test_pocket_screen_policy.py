import json
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
from benchmarks import reference_tiers
from benchmarks.screen_policy import DEFAULT_POLICY, load_policy  # noqa: E402


def _data():
    return json.loads(DEFAULT_POLICY.read_text())


def _load(tmp_path, data):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(data))
    return load_policy(path)


def test_default_policy_matches_legacy_flags_and_thresholds():
    assert isinstance(DEFAULT_POLICY, Path)
    policy = load_policy()

    assert policy.version == "pocket-screen-v1"
    assert policy.max_resolution == 2.5
    assert policy.pocket_radius == 6.0
    assert policy.coordinate_tolerance == 0.002
    assert policy.blocked_flags == reference_tiers._BLOCK
    assert policy.sensitivity_flags == reference_tiers._UNCERTAIN
    assert policy.review_flags == reference_tiers._REVIEW


def test_policy_is_immutable():
    policy = load_policy()

    with pytest.raises((AttributeError, TypeError, ValueError)):
        policy.max_resolution = 2.0


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data.update(extra="unknown"),
        lambda data: data["sensitivity_flags"].append(data["blocked_flags"][0]),
        lambda data: data["review_flags"].pop(),
        lambda data: data.update(version="future-policy"),
        lambda data: data.update(max_resolution=0),
        lambda data: data.update(pocket_radius=-1),
        lambda data: data.update(coordinate_tolerance=0),
        lambda data: data.update(coordinate_tolerance="invalid"),
    ],
)
def test_rejects_invalid_policy_configurations(tmp_path, mutate):
    data = _data()
    mutate(data)

    with pytest.raises(ValueError):
        _load(tmp_path, data)


def test_accepts_valid_alternate_resolution(tmp_path):
    data = _data()
    data["max_resolution"] = 2.0

    assert _load(tmp_path, data).max_resolution == 2.0
