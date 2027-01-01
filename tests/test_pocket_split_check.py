import pytest

pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("rdkit")
from benchmarks.pilot_manifest import GROUP_FIELDS, PilotManifest  # noqa: E402
from benchmarks.pocket_split_check import check_splits, read_mapping  # noqa: E402


def plan(*assignments):
    rows = []
    for key, group, split in assignments:
        excluded = key == "excluded"
        rows.append(
            dict(
                system_id=key,
                source_id="source",
                source_version="v1",
                reference_eligible=not excluded,
                exclusion_reason="unresolved" if excluded else None,
                split=split,
                **{name: group for name in GROUP_FIELDS},
            )
        )
    return PilotManifest(
        manifest_version="pilot-manifest-v1",
        eligibility_version="reference-eligibility-v1",
        split_policy_version="grouped-splits-v1",
        ready=False,
        target_system_count=20,
        planned_draws_per_system=4,
        systems=tuple(rows),
    )


def test_omitted_intermediate_cannot_hide_leakage_or_inflate_group_count():
    groups = pd.DataFrame({"joint": ["g", "g", "g"]}, index=["a", "historical", "b"])
    with pytest.raises(ValueError, match="multiple splits"):
        check_splits(plan(("a", "x", "pilot"), ("b", "y", "locked")), groups)
    with pytest.raises(ValueError, match="separately"):
        check_splits(plan(("a", "x", "pilot"), ("b", "y", "pilot")), groups)
    result = check_splits(plan(("a", "x", "pilot"), ("b", "x", "pilot")), groups)
    assert result == dict(status="consistent", systems=2, joint_groups=1, declared_groups=1)
    assert check_splits(plan(), groups)["status"] == "empty_plan"


def test_runtime_mapping_covers_excluded_systems_and_rejects_aliases(tmp_path):
    groups = pd.DataFrame({"joint": ["g", "g", "h"]}, index=["a", "b", "c"])
    manifest = plan(("runtime", "x", "pilot"), ("excluded", "y", "development"))
    with pytest.raises(ValueError, match="multiple splits"):
        check_splits(manifest, groups, {"runtime": "a", "excluded": "b"})
    for mapping in (None, {"runtime": "a"}, {"runtime": "a", "excluded": "a"}, {"runtime": "a", "excluded": "z"}):
        with pytest.raises(ValueError):
            check_splits(manifest, groups, mapping)
    path = tmp_path / "ids.csv"
    path.write_text("system_id,review_system_id\nruntime,a\nexcluded,c\n")
    assert check_splits(manifest, groups, read_mapping(path))["joint_groups"] == 2
    path.write_text("system_id,review_system_id\nruntime,a\nruntime,c\n")
    with pytest.raises(ValueError):
        read_mapping(path)
