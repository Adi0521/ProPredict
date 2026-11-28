"""
Tests for the Row B stability arm (sub-question B): does `score_only` non-additivity track
experimental epistasis?

Everything a conclusion rests on is tested without ProteinMPNN weights, without a GPU and
without the 90 MB ProteinGym parquet:

  * `benchmarks/epistasis_stats.py` is pure, so the epistasis arithmetic, the WT-offset
    invariance that licenses the primary readouts, the reliability formula and the grouped
    held-out comparison are all exercised directly on synthetic arrays;
  * the harness's data handling (`load_assay` exclusion rules, experimental-score semantics,
    PDB header parsing, domain selection) runs against a tiny parquet written in a tmpdir and
    hand-written PDB headers;
  * the INTERNAL arm (sub-question A) is run end-to-end against a fake oracle to assert its
    behaviour and output format did not change when the stability arm was added.
"""

import json
import math
import os

import numpy as np
import pytest

from benchmarks import benchmark_score_only_epistasis as bse
from benchmarks import epistasis_stats as es


# ---------------------------------------------------------------------------
# Epistasis arithmetic
# ---------------------------------------------------------------------------
def test_experimental_epistasis_matches_double_mutant_cycle():
    # DMS(AB) = -1.0, DMS(A) = -0.4, DMS(B) = -0.3, WT = 0 -> eps = -0.3
    assert es.experimental_epistasis(-1.0, -0.4, -0.3, 0.0) == pytest.approx(-0.3)
    # Perfectly additive pair -> exactly zero.
    assert es.experimental_epistasis(-0.7, -0.4, -0.3, 0.0) == pytest.approx(0.0)
    # A nonzero WT reference enters with a + sign.
    assert es.experimental_epistasis(-1.0, -0.4, -0.3, 0.5) == pytest.approx(0.2)


def test_model_effects_decomposition_is_exact():
    d1, d2, additive, eps = es.model_effects(f_double=-2.0, f_m1=-0.5, f_m2=-0.8, f_wt=0.0)
    assert (d1, d2) == (-0.5, -0.8)
    assert additive == pytest.approx(-1.3)
    assert eps == pytest.approx(-0.7)
    # The identity the additive-baseline comparison relies on.
    assert additive + eps == pytest.approx(-2.0 - 0.0)


def test_residue_pair_is_sorted_and_rejects_non_doubles():
    assert es.residue_pair("N41G:D28A") == (28, 41)
    assert es.residue_pair("D28A:N41G") == (28, 41)
    with pytest.raises(ValueError):
        es.residue_pair("D28A")


# ---------------------------------------------------------------------------
# The WT-offset invariance that licenses the primary readouts
# ---------------------------------------------------------------------------
def test_unknown_wt_offset_shifts_eps_exp_by_a_constant_only():
    rng = np.random.default_rng(7)
    dms_d = rng.normal(size=40)
    dms_1 = rng.normal(size=40)
    dms_2 = rng.normal(size=40)
    eps_0 = np.array([es.experimental_epistasis(d, a, b, 0.0) for d, a, b in zip(dms_d, dms_1, dms_2, strict=True)])
    eps_c = np.array([es.experimental_epistasis(d, a, b, 0.75) for d, a, b in zip(dms_d, dms_1, dms_2, strict=True)])
    assert np.allclose(eps_c - eps_0, 0.75)


def test_associations_are_invariant_to_the_wt_offset_except_the_intercept():
    rng = np.random.default_rng(11)
    x = rng.normal(size=60)  # eps_model
    y = 0.4 * x + rng.normal(scale=0.3, size=60)  # eps_exp at WT ref 0
    a0 = es.associations(x, y)
    a1 = es.associations(x, y + 1.3)  # a wrong WT reference
    for key in ("spearman", "pearson", "slope", "r_squared"):
        assert a1[key] == pytest.approx(a0[key], rel=1e-9, abs=1e-9)
    assert a1["intercept"] == pytest.approx(a0["intercept"] + 1.3)


def test_associations_degrade_gracefully_on_constant_input():
    out = es.associations([1.0, 1.0, 1.0, 1.0], [2.0, 3.0, 4.0, 5.0])
    assert np.isnan(out["spearman"]) and np.isnan(out["pearson"])


# ---------------------------------------------------------------------------
# Decoding-noise reliability
# ---------------------------------------------------------------------------
def test_reliability_is_one_for_identical_replicates():
    x = np.linspace(-1, 1, 30)
    out = es.reliability(x, x)
    assert out["valid"] is True
    assert out["reliability"] == pytest.approx(1.0)
    assert out["attenuation"] == pytest.approx(1.0)


def test_reliability_matches_the_formula_on_known_variances():
    rng = np.random.default_rng(3)
    signal = rng.normal(scale=1.0, size=4000)
    a = signal + rng.normal(scale=0.5, size=4000)
    b = signal + rng.normal(scale=0.5, size=4000)
    out = es.reliability(a, b)
    expected = 1.0 - (np.var(a - b, ddof=1) / 2) / ((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    assert out["reliability"] == pytest.approx(expected)
    # signal var 1, noise var 0.25 -> reliability ~ 1/1.25 = 0.8
    assert out["reliability"] == pytest.approx(0.8, abs=0.05)
    assert out["attenuation"] == pytest.approx(np.sqrt(out["reliability"]))


def test_reliability_flags_pure_noise_as_unstable_rather_than_trustworthy():
    rng = np.random.default_rng(5)
    a = rng.normal(size=200)
    b = rng.normal(size=200)  # independent: no shared signal
    out = es.reliability(a, b)
    # The point estimate scatters around 0 and can land just above it, so the guard that
    # matters is the CI: it must not be sold as a usable attenuation factor.
    assert out["reliability"] < 0.3
    assert out["stable"] is False
    assert out["reliability_ci95"][0] <= 0
    assert out["reason"]


def test_reliability_is_stable_when_the_shared_signal_dominates():
    rng = np.random.default_rng(41)
    signal = rng.normal(size=300)
    out = es.reliability(signal + rng.normal(scale=0.3, size=300), signal + rng.normal(scale=0.3, size=300))
    assert out["valid"] is True and out["stable"] is True
    assert out["reliability_ci95"][0] > 0


def test_reliability_reports_negative_estimates_as_invalid():
    # Anti-correlated replicates: the difference variance exceeds the spread.
    x = np.linspace(-1, 1, 50)
    out = es.reliability(x, -x)
    assert out["valid"] is False
    assert "attenuation" not in out
    assert out["reason"]


def test_reliability_flags_tiny_samples_and_rejects_mismatched_lengths():
    assert es.reliability([1.0, 2.0], [1.0, 2.0])["valid"] is False
    with pytest.raises(ValueError):
        es.reliability([1.0, 2.0, 3.0], [1.0, 2.0])


# ---------------------------------------------------------------------------
# D >= 3 draws: one-way random-effects ICC (Row C's estimator)
# ---------------------------------------------------------------------------
def _draw_matrix(n=300, d=5, signal_sd=1.0, noise_sd=0.2, seed=0):
    """(n, d) matrix of per-variant truth plus independent per-draw decoding noise."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.0, signal_sd, n)
    return mu[:, None] + rng.normal(0.0, noise_sd, (n, d))


def test_icc_recovers_known_variance_components():
    # ICC's definition on this generator: signal_var / (signal_var + noise_var).
    x = _draw_matrix(n=400, d=5, signal_sd=1.0, noise_sd=0.25, seed=7)
    true = 1.0**2 / (1.0**2 + 0.25**2)
    out = es.icc_reliability(x, n_boot=200)
    assert out["valid"] is True
    assert out["icc"] == pytest.approx(true, abs=0.02)
    assert out["noise_sd"] == pytest.approx(0.25, rel=0.1)
    assert out["signal_sd"] == pytest.approx(1.0, rel=0.1)
    assert out["n_variants"] == 400 and out["n_draws"] == 5


def test_icc_matches_the_two_draw_reliability_at_d_equals_two():
    """The new estimator GENERALISES the committed one rather than replacing it.

    At d=2 the ICC(1,1) algebra reduces to `1 - Var(a-b)/2 / ((Var(a)+Var(b))/2)`; the only
    difference is MSW's n(d-1) degrees of freedom, an O(1/n) effect. If this ever drifts, the
    two-draw numbers already published in Process/mutation-scoring-consistency.md and the new
    D-draw numbers would no longer be on the same scale.
    """
    for seed in (0, 1, 2, 3):
        x = _draw_matrix(n=300, d=2, signal_sd=1.0, noise_sd=0.4, seed=seed)
        old = es.reliability(x[:, 0], x[:, 1], n_boot=50)
        new = es.icc_reliability(x, n_boot=50)
        assert new["icc"] == pytest.approx(old["reliability"], abs=2e-3)


def test_icc_is_one_for_identical_draws_and_never_calls_pure_noise_stable():
    same = np.tile(np.linspace(0.0, 1.0, 50)[:, None], (1, 4))
    assert es.icc_reliability(same, n_boot=50)["icc"] == pytest.approx(1.0)

    # No shared per-variant signal at all: every draw is independent noise. The point estimate
    # scatters around zero and can land slightly positive, so what must hold is not `valid is
    # False` but that the interval refuses it: a near-zero ICC is never reported as usable.
    for seed in (5, 6, 7):
        out = es.icc_reliability(np.random.default_rng(seed).normal(size=(200, 4)), n_boot=100)
        assert abs(out["icc"]) < 0.06
        assert out["stable"] is False
        assert "reason" in out


def test_icc_f_interval_brackets_the_estimate_and_narrows_with_more_draws():
    narrow = es.icc_reliability(_draw_matrix(n=300, d=8, noise_sd=0.5, seed=11), n_boot=100)
    wide = es.icc_reliability(_draw_matrix(n=300, d=2, noise_sd=0.5, seed=11), n_boot=100)
    for out in (narrow, wide):
        lo, hi = out["icc_ci95_f"]
        assert lo < out["icc"] < hi
    assert (narrow["icc_ci95_f"][1] - narrow["icc_ci95_f"][0]) < (wide["icc_ci95_f"][1] - wide["icc_ci95_f"][0])


def test_draw_jackknife_needs_three_draws_and_finds_the_odd_draw_out():
    two = es.icc_reliability(_draw_matrix(n=100, d=2, seed=3), n_boot=50)
    assert two["draw_jackknife"]["valid"] is False

    # Draw 2 is noisier than the rest; dropping it should give the HIGHEST leave-one-out ICC.
    x = _draw_matrix(n=300, d=5, noise_sd=0.2, seed=4)
    x[:, 2] += np.random.default_rng(99).normal(0.0, 0.8, x.shape[0])
    loo = es.icc_reliability(x, n_boot=100)["draw_jackknife"]["icc_leave_one_out"]
    assert np.argmax(loo) == 2
    assert loo[2] > max(v for j, v in enumerate(loo) if j != 2)


def test_icc_treats_a_systematically_offset_draw_as_noise_not_as_signal():
    """One order-set sitting at a different level is absorbed into MSW, so the ICC goes DOWN.

    ICC(1,1) has no draw main effect, which makes it conservative for a retention rule — the
    direction a decision rule can tolerate. A two-way model would be needed to separate this
    from per-variant noise, and D=5 cannot support one.
    """
    x = _draw_matrix(n=300, d=5, noise_sd=0.2, seed=8)
    before = es.icc_reliability(x, n_boot=100)["icc"]
    x[:, 0] += 0.5
    after = es.icc_reliability(x, n_boot=100)["icc"]
    assert after < before


def test_naive_variant_and_draw_bootstrap_would_be_anticonservative():
    """Why `icc_reliability` does NOT resample draw columns with replacement.

    Duplicated columns contribute no within-variant spread, so the bootstrap MSW is attenuated
    by ~(d-1)/d and the resulting ICC distribution sits ABOVE the point estimate. Its lower
    bound would then clear a threshold the data does not actually support. Locked in as a test
    because the Row C design note originally called for exactly this resampling scheme.
    """
    x = _draw_matrix(n=300, d=5, noise_sd=0.3, seed=12)
    point = es.icc_reliability(x, n_boot=100)["icc"]
    rng = np.random.default_rng(1)
    naive = [es._icc_point(x[:, rng.integers(0, 5, size=5)])["icc"] for _ in range(300)]
    # Duplication can only remove within-variant spread, so the naive distribution is bounded
    # BELOW by the point estimate (hit exactly when the resample happens to be a permutation)
    # and centred above it. Any percentile lower bound taken from it is therefore >= the
    # estimate, which is not an interval at all.
    assert min(naive) >= point - 1e-12
    assert np.median(naive) > point
    assert np.percentile(naive, 2.5) >= point


def test_icc_is_deterministic_for_a_fixed_seed_and_rejects_malformed_input():
    x = _draw_matrix(n=120, d=4, seed=2)
    assert (
        es.icc_reliability(x, n_boot=100)["icc_ci95_boot_variants"]
        == (es.icc_reliability(x, n_boot=100)["icc_ci95_boot_variants"])
    )
    assert es.icc_reliability(np.zeros((2, 4)), n_boot=10)["valid"] is False  # n too small
    with pytest.raises(ValueError):
        es.icc_reliability([1.0, 2.0, 3.0])  # 1-D
    with pytest.raises(ValueError):
        es.icc_reliability(np.zeros((10, 1)))  # single draw
    with pytest.raises(ValueError):
        es.icc_reliability([[1.0, 2.0], [3.0, np.nan], [1.0, 1.0]])


# ---------------------------------------------------------------------------
# Dependence-aware uncertainty
# ---------------------------------------------------------------------------
def test_block_bootstrap_accepts_list_groups_and_counts_distinct_pairs():
    rng = np.random.default_rng(13)
    x = rng.normal(size=60)
    y = 0.5 * x + rng.normal(scale=0.5, size=60)
    groups = [[10, 20] if i % 3 == 0 else [11, 30] if i % 3 == 1 else [12, 40] for i in range(60)]
    out = es.block_bootstrap_ci(x, y, groups, stat="spearman", n_boot=200)
    assert out["n_groups"] == 3
    assert out["lo"] <= out["hi"]
    assert "block" in out["kind"]


def test_block_bootstrap_is_wider_than_the_individual_bootstrap_when_pairs_cluster():
    rng = np.random.default_rng(17)
    # 20 residue pairs, 10 near-duplicate doubles each: individual resampling sees 200
    # "independent" points, block resampling correctly sees 20.
    xs, ys, groups = [], [], []
    for g in range(20):
        base_x, base_y = rng.normal(), rng.normal()
        for _ in range(10):
            xs.append(base_x + rng.normal(scale=0.01))
            ys.append(base_y + rng.normal(scale=0.01))
            groups.append((g, g + 100))
    ind = es.bootstrap_ci(xs, ys, stat="pearson", n_boot=400)
    blk = es.block_bootstrap_ci(xs, ys, groups, stat="pearson", n_boot=400)
    assert (blk["hi"] - blk["lo"]) > (ind["hi"] - ind["lo"])
    assert ind["kind"].startswith("individual-double")


def test_bootstrap_is_deterministic_for_a_fixed_seed():
    rng = np.random.default_rng(19)
    x = rng.normal(size=40)
    y = rng.normal(size=40)
    a = es.bootstrap_ci(x, y, n_boot=100, seed=123)
    b = es.bootstrap_ci(x, y, n_boot=100, seed=123)
    assert (a["lo"], a["hi"]) == (b["lo"], b["hi"])


# ---------------------------------------------------------------------------
# Grouped held-out evaluation and the additive baseline
# ---------------------------------------------------------------------------
def test_grouped_folds_never_split_a_residue_pair_across_train_and_test():
    groups = [(i % 10, 100 + i % 10) for i in range(80)]
    folds = es.grouped_folds(groups, n_folds=5, seed=1)
    assert folds
    g = np.array([str(x) for x in groups])
    for train, test in folds:
        assert not (set(g[train]) & set(g[test]))


def test_additive_vs_full_prefers_the_full_model_when_epistasis_is_real():
    rng = np.random.default_rng(23)
    n = 240
    groups = [(i % 40, 100 + i % 40) for i in range(n)]
    d1 = rng.normal(size=n)
    d2 = rng.normal(size=n)
    eps = rng.normal(scale=1.0, size=n)
    x_add = d1 + d2
    x_full = x_add + eps
    # Experiment is a linear function of the FULL model effect (different units) + noise.
    y = 2.0 * x_full + 0.5 + rng.normal(scale=0.2, size=n)
    out = es.additive_vs_full(y, x_add, x_full, groups)
    assert out["held_out"]["valid"] is True
    assert out["held_out"]["full"]["pearson"] > out["held_out"]["additive"]["pearson"]
    assert out["held_out"]["delta_rmse_full_minus_additive"] < 0  # full predicts better
    assert out["n_groups"] == 40


def test_additive_vs_full_shows_no_gain_when_the_model_epistasis_is_noise():
    rng = np.random.default_rng(29)
    n = 240
    groups = [(i % 40, 100 + i % 40) for i in range(n)]
    d1 = rng.normal(size=n)
    d2 = rng.normal(size=n)
    x_add = d1 + d2
    x_full = x_add + rng.normal(scale=1.0, size=n)  # the extra term is pure noise
    y = 2.0 * x_add + rng.normal(scale=0.2, size=n)
    out = es.additive_vs_full(y, x_add, x_full, groups)
    assert out["held_out"]["full"]["pearson"] < out["held_out"]["additive"]["pearson"]
    delta = es.paired_delta_ci(y, x_add, x_full, groups, stat="pearson", n_boot=300)
    assert delta["hi"] < 0  # the full model is reliably WORSE here


def test_additive_vs_full_reports_in_sample_and_held_out_separately():
    rng = np.random.default_rng(31)
    n = 100
    groups = [(i, i + 1000) for i in range(n)]  # every double its own group
    x_add = rng.normal(size=n)
    x_full = x_add + rng.normal(size=n)
    y = rng.normal(size=n)
    out = es.additive_vs_full(y, x_add, x_full, groups)
    assert set(out["in_sample"]) == {"additive", "full"}
    # In-sample association of noise is not reported as predictive performance.
    assert out["held_out"]["n_scored"] == n


# ---------------------------------------------------------------------------
# Harness: assay loading, exclusions and experimental semantics
# ---------------------------------------------------------------------------
WT = "ACDEFGHIKL"


def _variant(seq, pos, aa):
    return seq[: pos - 1] + aa + seq[pos:]


def _write_parquet(tmp_path, rows):
    import pandas as pd

    path = os.path.join(tmp_path, "mini.parquet")
    pd.DataFrame(rows).to_parquet(path)
    return path


def _row(mutant, seq, score, dms_id="TEST_ASSAY"):
    return {
        "mutant": mutant,
        "mutated_sequence": seq,
        "target_seq": WT,
        "DMS_score": score,
        "DMS_id": dms_id,
    }


def test_load_assay_keeps_valid_variants_and_counts_every_exclusion(tmp_path):
    rows = [
        _row("A1V", _variant(WT, 1, "V"), -0.5),
        _row("C2S", _variant(WT, 2, "S"), -0.3),
        _row("D3N", _variant(WT, 3, "N"), -0.2),
        # usable double (both singles present)
        _row("A1V:C2S", _variant(_variant(WT, 1, "V"), 2, "S"), -1.0),
        # double whose second single was never measured -> excluded
        _row("A1V:E4Q", _variant(_variant(WT, 1, "V"), 4, "Q"), -1.1),
        # exclusion cases
        _row("A1", _variant(WT, 1, "V"), -0.4),  # unparseable
        _row("A99V", _variant(WT, 1, "V"), -0.4),  # position out of range
        _row("G1V", _variant(WT, 1, "V"), -0.4),  # WT letter mismatch (WT[0] == 'A')
        _row("C2S", _variant(WT, 2, "S"), -0.9),  # duplicate mutant
        _row("F5L", _variant(WT, 5, "L")[:-1], -0.4),  # sequence length mismatch
        _row("G6A", _variant(WT, 6, "A"), float("nan")),  # missing score
        _row("OTHER", WT, -1.0, dms_id="SOMETHING_ELSE"),  # different assay
    ]
    assay = bse.load_assay("TEST_ASSAY", parquet=_write_parquet(tmp_path, rows))

    assert assay.wt_seq == WT
    assert sorted(assay.singles) == ["A1V", "C2S", "D3N"]
    assert [d["mutant"] for d in assay.doubles] == ["A1V:C2S"]
    exc = assay.meta["exclusions"]
    assert exc["unparseable_mutant"] == 1
    assert exc["position_out_of_range"] == 1
    assert exc["wt_letter_mismatch"] == 1
    assert exc["duplicate_mutant"] == 1
    assert exc["sequence_length_mismatch"] == 1
    assert exc["missing_dms_score"] == 1
    assert exc["double_missing_a_single"] == 1
    assert assay.meta["n_doubles_usable"] == 1
    assert assay.meta["n_doubles_total"] == 2


def test_load_variants_shim_preserves_the_internal_arm_signature(tmp_path, monkeypatch):
    rows = [
        _row("A1V", _variant(WT, 1, "V"), -0.5),
        _row("C2S", _variant(WT, 2, "S"), -0.3),
        _row("A1V:C2S", _variant(_variant(WT, 1, "V"), 2, "S"), -1.0),
    ]
    path = _write_parquet(tmp_path, rows)
    monkeypatch.setattr(bse, "_PARQUET", path)
    wt, singles, doubles = bse.load_variants("TEST_ASSAY")
    assert wt == WT
    assert singles["A1V"] == (_variant(WT, 1, "V"), pytest.approx(-0.5))
    assert doubles[0]["components"] == ["A1V", "C2S"]


def test_experimental_semantics_records_the_unknown_wt_offset_and_checks_censoring(tmp_path):
    rows = [_row("A1V", _variant(WT, 1, "V"), -0.5), _row("C2S", _variant(WT, 2, "S"), -0.3)]
    rows.append(_row("A1V:C2S", _variant(_variant(WT, 1, "V"), 2, "S"), -1.0))
    assay = bse.load_assay("TEST_ASSAY", parquet=_write_parquet(tmp_path, rows))
    sem = bse.check_experimental_semantics(assay)
    assert sem["wt_row_present"] is False
    assert sem["wt_offset_known"] is False
    assert sem["wt_reference_assumed"] == 0.0
    assert sem["proteingym_source_column"] == "ddG_ML_float"
    assert sem["censoring_detected"] is False
    assert sem["score_range"] == [pytest.approx(-1.0), pytest.approx(-0.3)]


# ---------------------------------------------------------------------------
# Harness: structure metadata and domain selection
# ---------------------------------------------------------------------------
def test_pdb_metadata_reads_method_and_resolution():
    xray = "EXPDTA    X-RAY DIFFRACTION\nREMARK   2 RESOLUTION.    1.60 ANGSTROMS.\nATOM      1  N\n"
    nmr = "EXPDTA    SOLUTION NMR\nREMARK   2 RESOLUTION. NOT APPLICABLE.\nMODEL        1\nMODEL        2\n"
    mx = bse.pdb_metadata(xray)
    mn = bse.pdb_metadata(nmr)
    assert mx["method"] == "X-RAY DIFFRACTION" and mx["resolution_angstrom"] == pytest.approx(1.60)
    assert mn["method"] == "SOLUTION NMR" and mn["resolution_angstrom"] is None
    assert mn["n_models"] == 2 and mx["n_models"] == 1


def test_domain_selection_takes_the_first_eligible_candidates_in_order(monkeypatch):
    eligible = {"4G3O", "3L1X", "1PV0"}  # 3DKM deliberately ineligible here

    def fake_eval(dms_id, pdb_code, min_doubles=0):
        return {
            "dms_id": dms_id,
            "pdb_code": pdb_code,
            "eligible": pdb_code in eligible,
            "reasons": [] if pdb_code in eligible else ["synthetic rejection"],
        }

    monkeypatch.setattr(bse, "evaluate_domain", fake_eval)
    selected, records = bse.select_stability_domains(n_extra=2)
    assert [code for _, code in selected] == ["4G3O", "3L1X", "1PV0"]
    # Evaluation stops once the quota is filled, and that is recorded rather than silent.
    not_evaluated = [r["pdb_code"] for r in records if not r.get("evaluated", True)]
    assert "1V1C" in not_evaluated
    # The ineligible candidate keeps its rejection reason in the record.
    rejected = [r for r in records if r["pdb_code"] == "3DKM"][0]
    assert rejected["eligible"] is False and rejected["reasons"]


def test_domain_selection_reports_a_shortfall_instead_of_relaxing_criteria(monkeypatch):
    monkeypatch.setattr(
        bse,
        "evaluate_domain",
        lambda dms_id, pdb_code, min_doubles=0: {
            "dms_id": dms_id,
            "pdb_code": pdb_code,
            "eligible": pdb_code == "4G3O",
            "reasons": ["synthetic rejection"],
        },
    )
    selected, records = bse.select_stability_domains(n_extra=2)
    assert [code for _, code in selected] == ["4G3O"]
    assert all(r.get("evaluated", True) for r in records)  # every candidate was tried


# ---------------------------------------------------------------------------
# Internal arm (sub-question A) — behaviour preserved
# ---------------------------------------------------------------------------
class _Args:
    """argparse-shaped stand-in for the internal arm."""

    arm = "internal"
    n_doubles = 2
    decoding_orders = 8
    seed = 0
    noise_check = False
    force = False
    dms_id = None
    # The internal arm (sub-question A) was run under the upstream CLI, so reproducing its
    # committed artifact means pinning v1 — the harness default is now v2.
    score_protocol = "score_only/v1"

    def __init__(self, out):
        self.out = out


def test_internal_arm_still_writes_stamped_jsonl_with_the_same_epistasis_formula(tmp_path, monkeypatch):
    wt = WT
    s1, s2 = _variant(wt, 1, "V"), _variant(wt, 2, "S")
    dbl = _variant(s1, 2, "S")
    singles = {"A1V": (s1, -0.5), "C2S": (s2, -0.3)}
    doubles = [{"mutant": "A1V:C2S", "sequence": dbl, "dms_score": -1.0, "components": ["A1V", "C2S"]}]

    monkeypatch.setattr(bse, "load_variants", lambda dms_id: (wt, singles, doubles))
    monkeypatch.setattr(bse, "_fetch_pdb", lambda code: "RAW")
    monkeypatch.setattr(bse, "trim_pdb_to_dms", lambda raw, seq, code=None: "PDB")
    monkeypatch.setattr(bse, "_ca_distance", lambda pdb, i, j: 7.5)
    # f(WT)=0.0, f(A1V)=-0.1, f(C2S)=-0.2, f(double)=-0.5 -> eps = -0.5 - (-0.3) = -0.2
    monkeypatch.setattr(bse, "score_only_oracle", lambda *a, **k: [0.0, -0.1, -0.2, -0.5])
    monkeypatch.setattr(bse, "PROTEINMPNN_PATH", "/fake/proteinmpnn")

    out = os.path.join(tmp_path, "internal.jsonl")
    bse.cmd_internal(_Args(out))
    rows = [json.loads(line) for line in open(out)]
    assert len(rows) == 1
    assert rows[0]["mutant"] == "A1V:C2S"
    assert rows[0]["delta1"] == pytest.approx(-0.1)
    assert rows[0]["delta2"] == pytest.approx(-0.2)
    assert rows[0]["eps_model"] == pytest.approx(-0.2)
    assert rows[0]["ca_distance"] == pytest.approx(7.5)
    # No stability-arm keys leak into the internal arm's rows.
    assert "eps_exp" not in rows[0]


def test_internal_arm_refuses_to_overwrite_an_existing_artifact(tmp_path, monkeypatch):
    out = os.path.join(tmp_path, "internal.jsonl")
    with open(out, "w") as fh:
        fh.write("{}\n")
    monkeypatch.setattr(bse, "PROTEINMPNN_PATH", "/fake/proteinmpnn")
    with pytest.raises(SystemExit):
        bse.cmd_internal(_Args(out))
    assert open(out).read() == "{}\n"  # untouched


def test_default_internal_output_path_is_parameter_stamped():
    from benchmarks._artifacts import stamped_path

    path = stamped_path("/tmp", "score_only_epistasis", "jsonl", n=300, k=32)
    assert path.endswith("score_only_epistasis_n300_k32.jsonl")


# ---------------------------------------------------------------------------
# meta_analyze — Row C Study 2's primary estimand
# ---------------------------------------------------------------------------
def test_dl_closed_form_hand_computed_three_study_example():
    """Hand arithmetic, so the estimator is checked against algebra and not against itself.

    z = [0, 0.3, 0.6], every se = 0.1 so every fixed weight is 100:
        sum w = 300, mu_fixed = 0.3
        Q = 100*(0.09 + 0 + 0.09) = 18
        c = 300 - 30000/300 = 200
        tau2_DL = (18 - 2)/200 = 0.08
        w* = 1/(0.01+0.08) = 11.111..., se(mu) = sqrt(1/33.333...) = sqrt(0.03)
        I2 = (18 - 2)/18 = 8/9
    """
    r = es.meta_analyze([0.0, 0.3, 0.6], [0.1, 0.1, 0.1], transform="none", method="dl")
    assert r["q"] == pytest.approx(18.0)
    assert r["q_df"] == 2
    assert r["tau2"] == pytest.approx(0.08)
    assert r["i2"] == pytest.approx(8 / 9)
    assert r["z_mean"] == pytest.approx(0.3)
    assert r["se_z_mean"] == pytest.approx(math.sqrt(0.03))


def test_homogeneous_equal_se_case_reduces_to_the_plain_mean():
    """Q == k-1 exactly here, so tau2_DL is zero and the random-effects mean is the simple
    mean -- the degenerate case the estimator must not embellish."""
    r = es.meta_analyze([0.1, 0.2, 0.3], [0.1, 0.1, 0.1], transform="none", method="dl")
    assert r["q"] == pytest.approx(2.0)
    assert r["tau2"] == 0.0
    assert r["z_mean"] == pytest.approx(0.2)
    assert r["i2"] == 0.0


def test_tau2_zero_still_gets_a_t_based_prediction_interval():
    r = es.meta_analyze([0.1, 0.2, 0.3], [0.1, 0.1, 0.1], transform="none", method="dl")
    assert r["tau2"] == 0.0
    half = (r["pi95"][1] - r["pi95"][0]) / 2
    assert half == pytest.approx(r["t_multiplier_pi"] * r["se_z_mean"])
    assert half > 0


def test_recovers_a_known_mean_and_between_study_variance_at_large_k():
    rng = np.random.default_rng(20261128)
    k, mu_true, tau2_true, se = 400, 0.40, 0.04, 0.05
    truth = rng.normal(mu_true, math.sqrt(tau2_true), k)
    observed = truth + rng.normal(0.0, se, k)
    r = es.meta_analyze(observed, [se] * k, transform="none")
    assert r["z_mean"] == pytest.approx(mu_true, abs=0.02)
    assert r["tau2"] == pytest.approx(tau2_true, rel=0.15)


def test_prediction_interval_is_always_at_least_the_normal_confidence_interval():
    """Guaranteed: the PI adds tau2 to the variance and uses a larger multiplier. (It is NOT
    always wider than the Hartung-Knapp interval -- see the docstring -- so that is not
    asserted here.)"""
    rng = np.random.default_rng(7)
    for _ in range(200):
        k = int(rng.integers(3, 25))
        z = rng.normal(0.3, rng.uniform(0.0, 0.5), k)
        se = rng.uniform(0.02, 0.3, k)
        r = es.meta_analyze(z, se, transform="none")
        pi_w = r["pi95"][1] - r["pi95"][0]
        n_w = r["ci95_normal"][1] - r["ci95_normal"][0]
        assert pi_w >= n_w - 1e-12
        assert r["pi95"][0] <= r["ci95_normal"][0] + 1e-12
        assert r["pi95"][1] >= r["ci95_normal"][1] - 1e-12


def test_prediction_interval_multiplier_is_t_on_k_minus_2_df():
    """At k = 11 this is 2.26, not the normal 1.96. Substituting the normal quantile would
    narrow the interval that decides the study's headline by ~15%."""
    from scipy import stats as sps

    r = es.meta_analyze([0.2] * 11, [0.1] * 11, transform="none")
    assert r["t_multiplier_pi"] == pytest.approx(float(sps.t.ppf(0.975, 9)))
    assert r["t_multiplier_pi"] == pytest.approx(2.2622, abs=1e-3)
    assert r["t_multiplier_pi"] > float(sps.norm.ppf(0.975))


def test_shifting_every_effect_moves_the_mean_and_nothing_else():
    z = [0.1, 0.35, -0.05, 0.4, 0.2, 0.28, 0.02]
    se = [0.08, 0.12, 0.09, 0.15, 0.07, 0.11, 0.1]
    a = es.meta_analyze(z, se, transform="none")
    b = es.meta_analyze([v + 1.5 for v in z], se, transform="none")
    assert b["z_mean"] == pytest.approx(a["z_mean"] + 1.5)
    assert b["tau2"] == pytest.approx(a["tau2"])
    assert b["i2"] == pytest.approx(a["i2"])
    assert b["q"] == pytest.approx(a["q"])
    assert (b["pi95"][1] - b["pi95"][0]) == pytest.approx(a["pi95"][1] - a["pi95"][0])


def test_i2_is_bounded_and_zero_when_q_is_below_its_df():
    r = es.meta_analyze([0.2, 0.2001, 0.1999], [0.1, 0.1, 0.1], transform="none")
    assert r["i2"] == 0.0
    rng = np.random.default_rng(3)
    for _ in range(50):
        k = int(rng.integers(3, 20))
        r = es.meta_analyze(rng.normal(0, 0.3, k), rng.uniform(0.05, 0.3, k), transform="none")
        assert 0.0 <= r["i2"] <= 1.0


def test_tau2_confidence_interval_brackets_the_point_estimate():
    r = es.meta_analyze([0.0, 0.3, 0.6, 0.1, 0.45, 0.2], [0.1] * 6, transform="none", method="dl")
    lo, hi = r["tau2_ci95"]
    assert 0.0 <= lo <= r["tau2"] <= hi


def test_fisher_z_round_trip_and_bounds():
    rho = [0.21, 0.35, 0.05, 0.4, 0.12, 0.28, -0.05, 0.33, 0.19, 0.08, 0.25]
    r = es.meta_analyze(rho, [0.09] * 11)
    assert r["rho_mean"] == pytest.approx(math.tanh(r["z_mean"]))
    for lo, hi in (r["ci95_rho"], r["pi95_rho"]):
        assert -1.0 < lo < hi < 1.0
    # Monotone back-transform: bounds map in order, and each domain's z is arctanh of its rho.
    for d, raw in zip(r["per_domain"], rho, strict=True):
        assert d["z"] == pytest.approx(math.atanh(raw))


def test_weights_are_reported_and_sum_to_one():
    r = es.meta_analyze([0.1, 0.2, 0.3, 0.4], [0.05, 0.2, 0.1, 0.3], transform="none")
    assert sum(d["weight"] for d in r["per_domain"]) == pytest.approx(1.0)
    # A more precise domain carries more weight.
    assert r["per_domain"][0]["weight"] > r["per_domain"][3]["weight"]


def test_labels_are_carried_through():
    r = es.meta_analyze([0.1, 0.2, 0.3], [0.1] * 3, labels=["4G3O", "3DKM", "3L1X"], transform="none")
    assert [d["label"] for d in r["per_domain"]] == ["4G3O", "3DKM", "3L1X"]


def test_decision_rule_requires_both_conditions():
    """The pre-registered rule, applied by code. A positive mean whose prediction interval
    spans zero is 'holds on average, cannot be relied on for the next domain'."""
    tight = es.meta_analyze([0.30, 0.31, 0.29, 0.30, 0.32, 0.28], [0.02] * 6, transform="none")
    assert tight["ci95_excludes_zero"] and tight["pi95_lower_positive"]
    assert tight["generalizable"] is True

    spread = es.meta_analyze([0.60, -0.10, 0.45, 0.05, 0.70, -0.20], [0.05] * 6, transform="none")
    assert spread["pi95"][0] < 0
    assert spread["generalizable"] is False


def test_three_domains_is_allowed_but_loudly_caveated():
    r = es.meta_analyze([0.1, 0.3, 0.5], [0.1] * 3, transform="none")
    assert r["valid"] is True
    assert "small_k_caveat" in r
    assert r["t_multiplier_pi"] > 12  # t on 1 df


def test_fewer_than_three_domains_is_refused_as_row_b_was():
    for z in ([0.2, 0.3], [0.2]):
        r = es.meta_analyze(z, [0.1] * len(z), transform="none")
        assert r["valid"] is False
        assert "not estimable" in r["reason"]
        assert "pi95" not in r


def test_correlation_of_exactly_one_is_refused_not_nudged():
    with pytest.raises(ValueError, match="strictly inside"):
        es.meta_analyze([0.2, 0.5, 1.0], [0.1] * 3)
    with pytest.raises(ValueError, match="strictly inside"):
        es.meta_analyze([-1.0, 0.5, 0.2], [0.1] * 3)


def test_missing_ses_names_the_right_helper():
    with pytest.raises(ValueError, match="z_se_from_ci"):
        es.meta_analyze([0.2, 0.3, 0.4])


@pytest.mark.parametrize("se", [[0.1, 0.0, 0.1], [0.1, -0.2, 0.1], [0.1, float("nan"), 0.1]])
def test_non_positive_or_non_finite_ses_refused(se):
    with pytest.raises(ValueError, match="finite and strictly positive"):
        es.meta_analyze([0.2, 0.3, 0.4], se, transform="none")


def test_non_finite_effect_refused():
    with pytest.raises(ValueError, match="non-finite"):
        es.meta_analyze([0.2, float("inf"), 0.4], [0.1] * 3, transform="none")


def test_length_and_label_mismatches_refused():
    with pytest.raises(ValueError, match="differ in length"):
        es.meta_analyze([0.2, 0.3, 0.4], [0.1, 0.1], transform="none")
    with pytest.raises(ValueError, match="labels has length"):
        es.meta_analyze([0.2, 0.3, 0.4], [0.1] * 3, labels=["a", "b"], transform="none")


@pytest.mark.parametrize(
    "kwargs,match",
    [({"method": "paule-mandel"}, "unknown method"), ({"transform": "logit"}, "unknown transform")],
)
def test_unknown_method_or_transform_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        es.meta_analyze([0.2, 0.3, 0.4], [0.1] * 3, **kwargs)


def test_reml_and_dl_both_reported_whichever_is_primary():
    z, se = [0.0, 0.3, 0.6, 0.15, 0.4], [0.1] * 5
    reml = es.meta_analyze(z, se, transform="none", method="reml")
    dl = es.meta_analyze(z, se, transform="none", method="dl")
    assert reml["tau2"] == pytest.approx(reml["tau2_reml"])
    assert dl["tau2"] == pytest.approx(dl["tau2_dl"])
    # Both sensitivities are present under either primary, so neither can be chosen after the fact.
    for r in (reml, dl):
        assert r["tau2_reml"] >= 0 and r["tau2_dl"] >= 0
        assert r["ci95_dl"] and r["ci95_normal"] and r["ci95"]
    assert reml["reml_converged"] is True


def test_z_se_from_ci_round_trips_a_known_standard_error():
    z_true, se_true = 0.4, 0.085
    crit = 1.959963984540054
    lo, hi = math.tanh(z_true - crit * se_true), math.tanh(z_true + crit * se_true)
    assert es.z_se_from_ci(lo, hi) == pytest.approx(se_true, rel=1e-9)


def test_z_se_from_ci_rejects_impossible_intervals():
    with pytest.raises(ValueError, match="inverted"):
        es.z_se_from_ci(0.4, 0.1)
    with pytest.raises(ValueError, match="strictly inside"):
        es.z_se_from_ci(-1.0, 0.5)


def test_z_se_from_n_is_the_declared_sensitivity_and_refuses_tiny_n():
    assert es.z_se_from_n(300) == pytest.approx(1.06 / math.sqrt(297))
    with pytest.raises(ValueError, match="too small"):
        es.z_se_from_n(3)


def test_understated_ses_misattribute_noise_as_between_domain_heterogeneity():
    """Why the standard-error source is load-bearing — and it does NOT work the obvious way.

    The scatter among the domains' estimates is fixed by the data; the model splits it into
    real between-domain differences and within-domain imprecision. Understate the second and
    the leftover is pushed into the first: tau^2 and I^2 go UP, the pooled mean's interval is
    essentially unchanged because tau^2 absorbs the difference, and the prediction interval
    gets WIDER rather than narrower. The error is misattribution, not a uniform direction of
    conservatism -- so a guess about which way it biases the headline is not reliable, and this
    test pins the quantities that actually move.
    """
    rho = [0.21, 0.35, 0.05, 0.40, 0.12, 0.28, -0.05, 0.33, 0.19, 0.08, 0.25]
    se_formula = [es.z_se_from_n(300)] * 11
    se_boot = [2.5 * s for s in se_formula]  # a block bootstrap on dependent doubles lands wider
    understated = es.meta_analyze(rho, se_formula)
    honest = es.meta_analyze(rho, se_boot)

    # Noise booked as real heterogeneity.
    assert understated["tau2"] > honest["tau2"]
    assert understated["i2"] > honest["i2"] + 0.5

    # The pooled mean's interval barely notices, because tau^2 took up the slack.
    for a, b in zip(understated["ci95_rho"], honest["ci95_rho"], strict=True):
        assert a == pytest.approx(b, abs=5e-3)

    # And the prediction interval widens -- the opposite of the intuitive guess.
    w_understated = understated["pi95_rho"][1] - understated["pi95_rho"][0]
    w_honest = honest["pi95_rho"][1] - honest["pi95_rho"][0]
    assert w_understated > w_honest
    # Here that flips the pre-registered verdict, in the direction that REFUSES the claim.
    assert understated["generalizable"] is False
    assert honest["generalizable"] is True


# ---------------------------------------------------------------------------
# clustered_sign_test — superseding Row B's pooled sign test
# ---------------------------------------------------------------------------
def test_attainable_p_floor_is_two_over_two_to_the_k():
    assert es.min_attainable_p(3) == pytest.approx(0.25)
    assert es.min_attainable_p(6) == pytest.approx(2 / 64)
    assert es.min_attainable_p(11) == pytest.approx(2 / 2048)
    assert es.min_attainable_p(11, "greater") == pytest.approx(1 / 2048)


def test_three_clusters_cannot_reach_significance_at_all():
    """The structural reason Row B's pooled sign test could not be rescued: with three domains
    the clustered p-value floor is 0.25, so no cluster-level claim existed, however strong the
    effect. Same failure shape as tau^2 being inestimable at k = 3."""
    assert es.min_attainable_p(3) > 0.05
    # Every unit positive and large, three domains: still cannot clear 0.05.
    v = [0.9] * 8 + [0.8] * 8 + [0.95] * 8
    c = ["4G3O"] * 8 + ["3DKM"] * 8 + ["3L1X"] * 8
    r = es.clustered_sign_test(v, c)
    assert r["p_cluster_signflip"] >= 0.25
    assert "no_significance_attainable" in r
    # ...while the unit-level test it supersedes reports overwhelming significance.
    assert r["p_naive_sign"] < 1e-5


def test_exact_enumeration_matches_hand_arithmetic_at_k_three():
    """Cluster means 1, 2, 3. Over the 8 sign assignments the statistic mean(s*means) takes
    +-2, +-1.333.., +-0.666.., +-0 ... ; |T| >= |T_obs| = 2 happens for s = (+,+,+) and
    (-,-,-) only, so p = 2/8."""
    r = es.clustered_sign_test([1.0, 2.0, 3.0], ["a", "b", "c"])
    assert r["cluster_weighted_mean"] == pytest.approx(2.0)
    assert r["n_assignments"] == 8
    assert r["exact"] is True
    assert r["p_cluster_signflip"] == pytest.approx(2 / 8)


def test_all_clusters_positive_at_k_eleven_hits_the_floor_exactly():
    v, c = [], []
    for d in range(11):
        v += [0.2, 0.3, 0.1]
        c += [f"dom{d}"] * 3
    r = es.clustered_sign_test(v, c)
    assert r["p_cluster_signflip"] == pytest.approx(2 / 2048)
    assert r["p_cluster_signflip"] == pytest.approx(r["min_attainable_p"])
    assert "at_resolution_floor" in r
    assert "no_significance_attainable" not in r


def test_naive_sign_test_reproduces_row_bs_published_number():
    """Pins the number being superseded: 20 of 24 positive, two-sided binomial p ~ 0.0015,
    reported as 0.002 in Row B."""
    from scipy import stats as sps

    v = [0.2] * 20 + [-0.2] * 4
    c = ["4G3O"] * 8 + ["3DKM"] * 8 + ["3L1X"] * 8
    r = es.clustered_sign_test(v, c)
    assert r["n_positive"] == 20
    assert r["n_nonzero"] == 24
    assert r["p_naive_sign"] == pytest.approx(float(sps.binomtest(20, 24, 0.5).pvalue))
    assert r["p_naive_sign"] == pytest.approx(0.00152, abs=1e-4)
    # And the clustered test on the same data cannot go below 0.25.
    assert r["p_cluster_signflip"] >= 0.25


def test_cluster_weighting_differs_from_unit_pooling_when_sizes_differ():
    """The weighting choice is load-bearing, not cosmetic: one big negative domain flips the
    unit-pooled mean while the cluster-weighted mean stays positive."""
    v = [-0.3] * 30 + [0.4] * 3 + [0.5] * 3 + [0.45] * 3
    c = ["big"] * 30 + ["s1"] * 3 + ["s2"] * 3 + ["s3"] * 3
    r = es.clustered_sign_test(v, c)
    # Unit pooling: (30*-0.3 + 3*(0.4+0.5+0.45)) / 39 = -4.95/39 < 0
    assert r["unit_weighted_mean"] == pytest.approx(-4.95 / 39)
    # Cluster weighting: mean(-0.3, 0.4, 0.5, 0.45) > 0
    assert r["cluster_weighted_mean"] == pytest.approx(0.2625)


def test_design_effect_exceeds_one_under_within_cluster_correlation():
    """Units inside a cluster that move together carry less information than their count
    suggests, so the effective number of independent units is below n."""
    v, c = [], []
    for d, offset in enumerate([0.5, -0.4, 0.45, -0.35, 0.4, -0.3, 0.5, -0.45]):
        v += [offset] * 10  # perfectly correlated within cluster
        c += [f"d{d}"] * 10
    r = es.clustered_sign_test(v, c)
    assert r["design_effect"] > 1.5
    assert r["effective_n_units"] < r["n_units"]


def test_design_effect_near_one_without_within_cluster_structure():
    rng = np.random.default_rng(11)
    v = rng.normal(0.0, 1.0, 200)
    c = [f"d{i % 10}" for i in range(200)]  # cluster labels carry no signal
    r = es.clustered_sign_test(v, c, n_boot=4000)
    assert 0.5 < r["design_effect"] < 2.0


def test_symmetric_null_does_not_produce_a_small_p():
    v, c = [], []
    for d, m in enumerate([0.3, -0.3, 0.25, -0.25, 0.2, -0.2, 0.35, -0.35]):
        v += [m, m + 0.05, m - 0.05]
        c += [f"d{d}"] * 3
    r = es.clustered_sign_test(v, c)
    assert r["cluster_weighted_mean"] == pytest.approx(0.0, abs=1e-9)
    assert r["p_cluster_signflip"] > 0.5


def test_sign_flip_p_is_invariant_to_positive_rescaling():
    v = [0.3, -0.1, 0.4, 0.2, -0.05, 0.25, 0.15, 0.35, -0.2]
    c = ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    a = es.clustered_sign_test(v, c)
    b = es.clustered_sign_test([10.0 * x for x in v], c)
    assert a["p_cluster_signflip"] == pytest.approx(b["p_cluster_signflip"])
    assert a["n_positive"] == b["n_positive"]


def test_one_sided_alternatives_halve_the_floor_and_differ():
    v, c = [], []
    for d in range(11):
        v += [0.2, 0.3]
        c += [f"d{d}"] * 2
    greater = es.clustered_sign_test(v, c, alternative="greater")
    less = es.clustered_sign_test(v, c, alternative="less")
    assert greater["p_cluster_signflip"] == pytest.approx(1 / 2048)
    assert less["p_cluster_signflip"] == pytest.approx(1.0)
    assert greater["min_attainable_p"] == pytest.approx(1 / 2048)


def test_sampled_path_above_the_exact_threshold_is_reproducible():
    v, c = [], []
    for d in range(20):
        v += [0.2, 0.1, 0.3]
        c += [f"d{d}"] * 3
    a = es.clustered_sign_test(v, c, n_perm=4000, seed=5)
    b = es.clustered_sign_test(v, c, n_perm=4000, seed=5)
    assert a["exact"] is False
    assert a["n_assignments"] == 4000
    assert a["p_cluster_signflip"] == b["p_cluster_signflip"]
    # The observed assignment stays in the reference set, so the p-value is never zero.
    assert a["p_cluster_signflip"] >= 1 / 4000


def test_zero_values_are_excluded_from_signs_and_counted():
    v = [0.2, 0.0, -0.1, 0.3, 0.0, 0.25, 0.4, -0.2, 0.1]
    c = ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    r = es.clustered_sign_test(v, c)
    assert r["n_zero_excluded_from_signs"] == 2
    assert r["n_nonzero"] == 7
    assert r["n_positive"] == 5


def test_single_unit_clusters_are_flagged_not_dropped():
    r = es.clustered_sign_test([0.2, 0.3, 0.1, 0.4], ["a", "a", "b", "c"])
    assert r["k_clusters"] == 3
    assert r["single_unit_clusters"] == ["b", "c"]


def test_cluster_bootstrap_interval_is_reported_for_size():
    v, c = [], []
    for d in range(11):
        v += [0.2, 0.3, -0.1]
        c += [f"d{d}"] * 3
    r = es.clustered_sign_test(v, c)
    lo, hi = r["cluster_boot_ci95_fraction_positive"]
    assert 0.0 <= lo <= hi <= 1.0
    mlo, mhi = r["cluster_boot_ci95_median"]
    assert mlo <= r["median"] <= mhi


def test_fewer_than_three_clusters_is_refused():
    for c in (["a", "a", "b", "b"], ["a", "a", "a"]):
        r = es.clustered_sign_test([0.1, 0.2, 0.3, 0.4][: len(c)], c)
        assert r["valid"] is False
        assert "cluster-level test can reach" in r["reason"]
        assert "p_cluster_signflip" not in r


def test_non_finite_values_and_length_mismatch_refused():
    with pytest.raises(ValueError, match="non-finite"):
        es.clustered_sign_test([0.1, float("nan"), 0.3], ["a", "b", "c"])
    with pytest.raises(ValueError, match="differ in length"):
        es.clustered_sign_test([0.1, 0.2, 0.3], ["a", "b"])


def test_unknown_alternative_refused():
    with pytest.raises(ValueError, match="unknown alternative"):
        es.clustered_sign_test([0.1, 0.2, 0.3], ["a", "b", "c"], alternative="positive")
