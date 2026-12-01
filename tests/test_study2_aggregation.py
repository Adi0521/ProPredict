"""Step 2.5 aggregation: the A3 screen, the se-source wiring, and the sign-test scope.

These are pure tests of the glue. The estimators themselves are covered in
`tests/test_epistasis_stats.py`; what can go wrong here is feeding them the wrong thing.
"""

import importlib
import math

import pytest

agg = importlib.import_module("benchmarks.analyze_study2_aggregation")


def _rec(code, rho, n_blocks, lo, hi, *, n_pairs=300, pairs=(0.2, 0.3)):
    return {
        "pdb_code": code,
        "dms_id": f"{code}_assay",
        "rho": rho,
        "rho_mean_of_draws": rho,
        "n_pairs": n_pairs,
        "n_blocks": n_blocks,
        "block_lo": lo,
        "block_hi": hi,
        "indiv_lo": rho - 0.05,
        "indiv_hi": rho + 0.05,
        "icc_single_draw": 0.95,
        "per_pair_spearman": list(pairs),
    }


# --- amendment A3, clause 1: block count ---------------------------------------------------


def test_single_block_domain_is_excluded_with_the_block_count_named():
    s = agg.screen_for_meta([_rec("AAAA", 0.3, 1, 0.3, 0.3)])
    assert [r["pdb_code"] for r in s["kept"]] == []
    reasons = s["excluded"][0]["exclusion_reasons"]
    # A single block gives a zero-width interval too, so both clauses fire.
    assert any("1 residue-pair block" in r and ">= 3" in r for r in reasons)
    assert any("non-positive interval width" in r for r in reasons)


def test_two_block_domain_is_excluded():
    s = agg.screen_for_meta([_rec("AAAA", 0.3, 2, 0.1, 0.5)])
    assert len(s["excluded"]) == 1 and not s["kept"]


def test_three_block_domain_is_kept():
    s = agg.screen_for_meta([_rec("AAAA", 0.3, 3, 0.1, 0.5)])
    assert [r["pdb_code"] for r in s["kept"]] == ["AAAA"]
    assert not s["excluded"]


# --- amendment A3, clause 2: boundary-saturated intervals ----------------------------------


def test_upper_bound_at_exactly_one_is_excluded_even_with_enough_blocks():
    """1W4G: 3 blocks, block CI [0.028, 1.000]. Fisher-z is undefined at the boundary."""
    s = agg.screen_for_meta([_rec("1W4G", 0.255, 3, 0.028, 1.0)])
    assert not s["kept"]
    assert "boundary" in s["excluded"][0]["exclusion_reasons"][0]


def test_lower_bound_at_minus_one_is_excluded():
    s = agg.screen_for_meta([_rec("AAAA", -0.3, 5, -1.0, 0.2)])
    assert not s["kept"]


def test_bound_just_inside_one_is_kept():
    s = agg.screen_for_meta([_rec("AAAA", 0.9, 3, 0.1, 0.999)])
    assert [r["pdb_code"] for r in s["kept"]] == ["AAAA"]


def test_inverted_interval_is_excluded_not_silently_reversed():
    s = agg.screen_for_meta([_rec("AAAA", 0.3, 5, 0.6, 0.2)])
    assert not s["kept"]
    assert "non-positive interval width" in s["excluded"][0]["exclusion_reasons"][0]


def test_exclusion_accumulates_every_reason_rather_than_the_first():
    s = agg.screen_for_meta([_rec("AAAA", 0.3, 1, 0.3, 1.0)])
    assert len(s["excluded"][0]["exclusion_reasons"]) == 2


def test_screen_does_not_look_at_the_effect_size():
    """The rule must be blind to rho: same geometry, opposite signs, same verdict."""
    hi = agg.screen_for_meta([_rec("AAAA", 0.9, 4, 0.8, 0.95)])
    lo = agg.screen_for_meta([_rec("BBBB", -0.9, 4, -0.95, -0.8)])
    assert len(hi["kept"]) == len(lo["kept"]) == 1


# --- standard-error source wiring ----------------------------------------------------------


def test_block_bootstrap_se_is_wider_than_individual_double_se():
    """The whole reason A3 costs domains: the correct SE is the wider one."""
    r = _rec("AAAA", 0.3, 5, 0.05, 0.55)
    import benchmarks.epistasis_stats as es

    assert es.z_se_from_ci(r["block_lo"], r["block_hi"]) > es.z_se_from_ci(r["indiv_lo"], r["indiv_hi"])


def test_each_se_source_reaches_meta_analyze_and_they_differ():
    recs = [
        _rec("AAAA", 0.20, 5, 0.00, 0.40),
        _rec("BBBB", 0.40, 5, 0.20, 0.60),
        _rec("CCCC", 0.60, 5, 0.40, 0.80),
    ]
    out = {src: agg._meta(recs, src) for src in ("block_bootstrap", "individual_double", "textbook_n")}
    for src, v in out.items():
        assert v["k"] == 3, src
        assert v["se_source"] == src
    ses = [v["per_domain"][0]["se_z"] for v in out.values()]
    assert len({round(x, 6) for x in ses}) == 3


def test_zero_width_interval_is_refused_with_the_domain_named():
    recs = [_rec("AAAA", 0.3, 5, 0.3, 0.3), _rec("BBBB", 0.4, 5, 0.2, 0.6), _rec("CCCC", 0.5, 5, 0.3, 0.7)]
    with pytest.raises(ValueError, match="AAAA"):
        agg._meta(recs, "block_bootstrap")


def test_mean_of_draws_effect_field_is_actually_used():
    recs = [_rec(c, 0.3, 5, 0.1, 0.5) for c in ("AAAA", "BBBB", "CCCC")]
    for r in recs:
        r["rho_mean_of_draws"] = 0.6
    a = agg._meta(recs, "block_bootstrap", effect="rho")
    b = agg._meta(recs, "block_bootstrap", effect="rho_mean_of_draws")
    assert a["rho_mean"] < b["rho_mean"]
    assert b["effect_field"] == "rho_mean_of_draws"


# --- sign-test scope -----------------------------------------------------------------------


def test_sign_test_uses_every_domain_including_those_the_screen_drops():
    """A3 removes degenerate STANDARD ERRORS; the sign test consumes none, so it keeps all."""
    recs = [
        _rec("AAAA", 0.3, 1, 0.3, 0.3, pairs=(0.4,)),
        _rec("BBBB", 0.3, 5, 0.1, 0.5, pairs=(0.2, 0.3)),
        _rec("CCCC", 0.3, 5, 0.1, 0.5, pairs=(0.1, 0.5)),
    ]
    assert len(agg.screen_for_meta(recs)["kept"]) == 2
    st = agg._sign_test(recs)
    assert st["k_clusters"] == 3
    assert st["n_units"] == 5


def test_sign_test_clusters_by_domain_not_by_pair():
    recs = [_rec(c, 0.3, 5, 0.1, 0.5, pairs=(0.1, 0.2, 0.3)) for c in ("AAAA", "BBBB", "CCCC")]
    st = agg._sign_test(recs)
    assert st["k_clusters"] == 3 and st["n_units"] == 9
    assert st["min_attainable_p"] == pytest.approx(2 / 2**3)


def test_non_finite_pair_values_are_dropped_not_passed_through():
    recs = [_rec(c, 0.3, 5, 0.1, 0.5, pairs=(0.2, float("nan"))) for c in ("AAAA", "BBBB", "CCCC")]
    st = agg._sign_test(recs)
    assert st["n_units"] == 3
    assert all(math.isfinite(v) for v in [st["unit_weighted_mean"]])


# --- stratum-level assembly ----------------------------------------------------------------


def test_fewer_than_three_surviving_domains_reports_invalid_rather_than_raising(monkeypatch):
    recs = [_rec("AAAA", 0.3, 5, 0.1, 0.5), _rec("BBBB", 0.3, 1, 0.3, 0.3)]
    monkeypatch.setattr(agg, "load_stratum", lambda *a, **k: recs)
    out = agg.analyze_stratum("xray")
    assert out["primary"]["valid"] is False
    assert "refuses k < 3" in out["primary"]["reason"]
    assert out["sign_test"]["k_clusters"] == 2  # the sign test still ran on both


def test_primary_stratum_flag_follows_the_preregistration(monkeypatch):
    recs = [_rec(c, 0.3, 5, 0.1, 0.5) for c in ("AAAA", "BBBB", "CCCC")]
    monkeypatch.setattr(agg, "load_stratum", lambda *a, **k: recs)
    assert agg.analyze_stratum("xray")["is_primary"] is True
    assert agg.analyze_stratum("nmr")["is_primary"] is False


def test_excluded_domains_are_reported_with_rho_and_reasons_not_dropped(monkeypatch):
    recs = [_rec(c, 0.3, 5, 0.1, 0.5) for c in ("AAAA", "BBBB", "CCCC")] + [_rec("ZZZZ", 0.77, 1, 0.77, 0.77)]
    monkeypatch.setattr(agg, "load_stratum", lambda *a, **k: recs)
    ex = agg.analyze_stratum("xray")["screen"]["excluded"]
    assert len(ex) == 1
    assert ex[0]["pdb_code"] == "ZZZZ" and ex[0]["rho"] == 0.77 and ex[0]["reasons"]


def test_no_cross_stratum_pooling_key_is_produced(monkeypatch):
    recs = [_rec(c, 0.3, 5, 0.1, 0.5) for c in ("AAAA", "BBBB", "CCCC")]
    monkeypatch.setattr(agg, "load_stratum", lambda *a, **k: recs)
    out = agg.analyze_stratum("xray")
    assert not any("pool" in k.lower() or "combined" in k.lower() for k in out)
