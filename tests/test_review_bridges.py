from benchmarks.review_bridges import component_effects


def test_effects_count_primary_rows_after_grouping_all_rows():
    rows = {
        "p1": {"tier": "primary_review", "entry": "a", "ligand_50": "bridge"},
        "x1": {"tier": "sensitivity_review", "entry": "a", "ligand_50": "bridge"},
        "x2": {"tier": "unresolved", "entry": "b", "ligand_50": "bridge"},
        "p2": {"tier": "primary_review", "entry": "b", "ligand_50": ""},
    }

    effects = component_effects(rows)

    assert effects["bridge"] == {
        "component_label": "bridge",
        "row_count": 3,
        "baseline_groups_touched": 2,
        "baseline_groups_with_primary_rows": 2,
        "primary_group_count_reduction_when_added_alone": 1,
        "primary_group_count_increase_when_removed_from_all": 1,
    }


def test_removal_effect_is_zero_when_another_label_redundantly_bridges_excluded_rows():
    rows = {
        "p1": {"tier": "primary_review", "entry": "a", "ligand_50": "first"},
        "x1": {"tier": "sensitivity_review", "entry": "a", "ligand_50": "second"},
        "x2": {"tier": "unresolved", "entry": "b", "ligand_50": "second"},
        "p2": {"tier": "primary_review", "entry": "b", "ligand_50": "first"},
    }

    effects = component_effects(rows)

    assert effects["first"]["primary_group_count_reduction_when_added_alone"] == 1
    assert effects["second"]["primary_group_count_reduction_when_added_alone"] == 1
    assert effects["first"]["primary_group_count_increase_when_removed_from_all"] == 0
    assert effects["second"]["primary_group_count_increase_when_removed_from_all"] == 0
