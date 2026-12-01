"""Tests for Row C Study 2's D-draw stability harness (step 2.3).

`_score_batch` is monkeypatched throughout, so nothing here needs ProteinMPNN weights, a GPU
or the ProteinGym parquet. What is tested is the bookkeeping that a scoring run cannot check
for itself: which domains get selected and how, that D draws of the same panel line up into a
matrix, that an artifact at one D can neither be reused nor overwritten at another, that the
primary association comes from draw 1 alone, and that comparability with the published
two-draw numbers is MEASURED rather than assumed.
"""

import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks import benchmark_score_only_epistasis as bse  # noqa: E402
from benchmarks import epistasis_stats as es  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures: a tiny synthetic assay and a deterministic fake scorer
# ---------------------------------------------------------------------------
WT = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIK"  # 49 aa


def _mut_seq(wt, subs):
    s = list(wt)
    for a, pos, b in subs:
        assert s[pos - 1] == a
        s[pos - 1] = b
    return "".join(s)


def _make_assay(n_doubles=40):
    """Doubles over a handful of position pairs, so residue-pair blocking has groups."""
    singles, doubles = {}, []
    positions = [3, 7, 11, 15, 19, 23]
    for p in positions:
        for b in "WY":
            lab = f"{WT[p - 1]}{p}{b}"
            singles[lab] = (_mut_seq(WT, [(WT[p - 1], p, b)]), 0.1 * p + (0.3 if b == "W" else -0.2))
    rng = np.random.default_rng(0)
    for i in range(n_doubles):
        p1, p2 = positions[i % 3], positions[3 + (i // 3) % 3]
        b1, b2 = "WY"[i % 2], "WY"[(i + 1) % 2]
        m1, m2 = f"{WT[p1 - 1]}{p1}{b1}", f"{WT[p2 - 1]}{p2}{b2}"
        lab = f"{m1}:{m2}"
        if any(d["mutant"] == lab for d in doubles):
            continue
        doubles.append(
            {
                "mutant": lab,
                "sequence": _mut_seq(WT, [(WT[p1 - 1], p1, b1), (WT[p2 - 1], p2, b2)]),
                "dms_score": float(singles[m1][1] + singles[m2][1] + rng.normal(0, 0.4)),
                "components": [m1, m2],
            }
        )
    meta = {
        "dms_id": "TEST_HUMAN_Tsuboyama_2023_1ABC",
        "parquet_path": "/fake/parquet",
        "parquet_bytes": 1,
        "rows_for_assay": len(singles) + len(doubles),
        "n_singles_usable": len(singles),
        "n_doubles_total": len(doubles),
        "n_doubles_usable": len(doubles),
        "wt_length": len(WT),
        "exclusions": {},
    }
    return bse.Assay("TEST_HUMAN_Tsuboyama_2023_1ABC", WT, singles, doubles, meta)


ASSAY = _make_assay()


def _fake_pdb(n=None):
    n = len(WT) if n is None else n
    lines = []
    for i in range(1, n + 1):
        lines.append(f"ATOM  {i:>5} CA   ALA A{i:>4}    {i * 1.5:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C")
    return "\n".join(lines) + "\nEND\n"


@pytest.fixture
def harness(monkeypatch, tmp_path):
    """Patch every boundary the harness has to the outside world."""
    monkeypatch.setattr(bse, "PROTEINMPNN_PATH", "/fake/proteinmpnn")
    monkeypatch.setattr(bse, "_proteinmpnn_rev", lambda: "deadbeef")
    monkeypatch.setattr(bse, "load_assay", lambda dms_id, parquet=None: ASSAY)
    monkeypatch.setattr(bse, "_fetch_pdb", lambda code: _fake_pdb())
    monkeypatch.setattr(bse, "trim_pdb_to_dms", lambda raw, seq, code=None: raw)
    monkeypatch.setattr(
        bse, "pdb_metadata", lambda raw: {"method": "X-RAY DIFFRACTION", "resolution_angstrom": 1.6, "n_models": 1}
    )
    monkeypatch.setattr(bse, "check_experimental_semantics", lambda assay: {"ok": True})

    calls = []

    def fake_score(pdb, seqs, decoding_orders, mpnn_seed, protocol=bse.SCORE_PROTOCOL_V2):
        calls.append({"seqs": list(seqs), "seed": mpnn_seed, "k": decoding_orders})
        # Deterministic in (sequence, seed): a sequence-dependent signal plus seed-dependent noise.
        out = []
        for s in seqs:
            signal = sum((i + 1) * (ord(c) % 7) for i, c in enumerate(s)) % 1000 / 1000.0
            noise = ((hash((s, mpnn_seed)) % 2000) / 2000.0 - 0.5) * 0.02
            out.append(float(signal + noise))
        return out, 0.01

    monkeypatch.setattr(bse, "_score_batch", fake_score)
    return {"calls": calls, "out_dir": str(tmp_path)}


class _Args:
    """Mirrors the argparse namespace the study2 path reads."""

    def __init__(self, out_dir, **over):
        self.n_doubles = 40
        self.decoding_orders = 8
        self.draws = 5
        self.seeds = [37, 38, 39, 40, 41]
        self.sampling_seed = 0
        self.score_protocol = bse.SCORE_PROTOCOL_V2
        self.dms_wt = 0.0
        self.bootstrap_seed = 20261117
        self.stratum = "xray"
        self.max_domains = None
        self.selection_seed = 20261128
        self.eligibility = None
        self.verify_legacy = None
        self.legacy_subset = 20
        self.out_dir = out_dir
        self.force = False
        self.rescore = False
        self.reanalyze = False
        self.hash_parquet = False
        self.dms_id = None
        self.__dict__.update(over)


def _eligibility_file(tmp_path, n_xray=4, n_nmr=3):
    records = []
    for i in range(n_xray):
        records.append(
            {
                "dms_id": f"X{i}_HUMAN_Tsuboyama_2023_{1000 + i}",
                "pdb_code": f"{1000 + i}",
                "stratum": "xray",
                "eligible": True,
                "reasons": [],
            }
        )
    for i in range(n_nmr):
        records.append(
            {
                "dms_id": f"N{i}_HUMAN_Tsuboyama_2023_{2000 + i}",
                "pdb_code": f"{2000 + i}",
                "stratum": "nmr",
                "eligible": True,
                "reasons": [],
            }
        )
    records.append(
        {
            "dms_id": "BAD_HUMAN_Tsuboyama_2023_3000",
            "pdb_code": "3000",
            "stratum": "xray",
            "eligible": False,
            "reasons": ["only 279 usable doubles (< 300)"],
        }
    )
    path = os.path.join(str(tmp_path), "elig.json")
    with open(path, "w") as fh:
        json.dump({"rule": {"min_usable_doubles": 300}, "records": records}, fh)
    return path


# ---------------------------------------------------------------------------
# Selection — the quota and its ordering artifact are gone
# ---------------------------------------------------------------------------
def test_selection_takes_every_qualifier_when_no_cap(tmp_path):
    elig = bse.load_study2_eligibility(_eligibility_file(tmp_path))
    selected, rec = bse.select_study2_domains(elig, stratum="xray")
    assert len(selected) == 4
    assert rec["n_qualifying"] == 4
    assert "did not bind" in rec["selection"]


def test_ineligible_domains_are_never_selected(tmp_path):
    elig = bse.load_study2_eligibility(_eligibility_file(tmp_path))
    _, rec = bse.select_study2_domains(elig, stratum="xray")
    assert all("3000" != e["pdb_code"] for e in rec["selected"])


def test_strata_are_kept_apart(tmp_path):
    elig = bse.load_study2_eligibility(_eligibility_file(tmp_path))
    xray, _ = bse.select_study2_domains(elig, stratum="xray")
    nmr, _ = bse.select_study2_domains(elig, stratum="nmr")
    both, _ = bse.select_study2_domains(elig, stratum="both")
    assert len(xray) == 4 and len(nmr) == 3 and len(both) == 7
    assert set(xray).isdisjoint(set(nmr))


def test_cap_draws_at_random_under_a_recorded_seed_not_first_come(tmp_path):
    """Row B's three domains were chosen by a quota that stopped at three, so the eligibility
    ORDERING picked them. A cap here must not reproduce that."""
    elig = bse.load_study2_eligibility(_eligibility_file(tmp_path, n_xray=8))
    a, rec_a = bse.select_study2_domains(elig, stratum="xray", max_domains=3, selection_seed=1)
    b, _ = bse.select_study2_domains(elig, stratum="xray", max_domains=3, selection_seed=1)
    c, _ = bse.select_study2_domains(elig, stratum="xray", max_domains=3, selection_seed=2)
    assert a == b  # reproducible under the recorded seed
    assert len(a) == 3
    assert rec_a["n_qualifying"] == 8 and len(rec_a["qualifying"]) == 8  # full list retained
    assert "at random" in rec_a["selection"]
    # Two different seeds should not both give the first three in order.
    first_three = [(r["dms_id"], r["pdb_code"]) for r in rec_a["qualifying"][:3]]
    assert not (a == first_three and c == first_three)


def test_unknown_stratum_refused(tmp_path):
    elig = bse.load_study2_eligibility(_eligibility_file(tmp_path))
    with pytest.raises(ValueError, match="unknown stratum"):
        bse.select_study2_domains(elig, stratum="cryoem")


def test_missing_eligibility_artifact_points_at_step_two_zero(tmp_path):
    with pytest.raises(SystemExit, match="screen_study2_domains"):
        bse.load_study2_eligibility(os.path.join(str(tmp_path), "nope.json"))


# ---------------------------------------------------------------------------
# Stamping and configuration identity
# ---------------------------------------------------------------------------
def test_stamp_carries_draws_and_seeds(harness):
    args = _Args(harness["out_dir"])
    p = bse.study2_out_path(args.out_dir, "4G3O", args)
    assert os.path.basename(p) == "score_only_epistasis_study2_4G3O_n40_k8_d5_s37-41_v2.json"


def test_seed_tag_compacts_consecutive_and_lists_gaps():
    assert bse._seed_tag([37, 38, 39, 40, 41]) == "37-41"
    assert bse._seed_tag([37, 39, 41]) == "37.39.41"


def test_a_five_draw_run_cannot_land_on_a_two_draw_artifacts_name(harness):
    args = _Args(harness["out_dir"])
    study2 = os.path.basename(bse.study2_out_path(args.out_dir, "4G3O", args))
    legacy = "score_only_epistasis_stability_4G3O_n300_k32_v2.json"
    assert study2 != legacy
    assert "_d5_" in study2 and "_d" not in legacy


def test_changing_draws_or_seeds_changes_the_artifact_path(harness):
    base = _Args(harness["out_dir"])
    assert bse.study2_out_path(base.out_dir, "X", base) != bse.study2_out_path(
        base.out_dir, "X", _Args(base.out_dir, draws=3, seeds=[37, 38, 39])
    )
    assert bse.study2_out_path(base.out_dir, "X", base) != bse.study2_out_path(
        base.out_dir, "X", _Args(base.out_dir, seeds=[37, 39, 41, 43, 45])
    )


def test_artifact_is_reused_only_when_the_whole_config_matches(harness, capsys):
    args = _Args(harness["out_dir"])
    path = bse.study2_out_path(args.out_dir, "1ABC", args)
    first = bse.run_study2_domain("TEST_HUMAN_Tsuboyama_2023_1ABC", "1ABC", args, path)
    n_calls = len(harness["calls"])
    second = bse.run_study2_domain("TEST_HUMAN_Tsuboyama_2023_1ABC", "1ABC", args, path)
    assert second["config_id"] == first["config_id"]
    assert len(harness["calls"]) == n_calls  # no rescoring
    assert "reusing completed artifact" in capsys.readouterr().out


def test_a_different_seed_list_refuses_to_overwrite_without_force(harness):
    args = _Args(harness["out_dir"])
    path = bse.study2_out_path(args.out_dir, "1ABC", args)
    bse.run_study2_domain("TEST_HUMAN_Tsuboyama_2023_1ABC", "1ABC", args, path)
    other = _Args(harness["out_dir"], seeds=[37, 38, 39, 40, 99])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        bse.run_study2_domain("TEST_HUMAN_Tsuboyama_2023_1ABC", "1ABC", other, path)


def test_old_schema_artifact_is_refused_not_reinterpreted(harness):
    """The two-draw artifacts store one eps_model per pair; this path stores D. Reading one as
    the other would silently produce a (n, 1) matrix."""
    args = _Args(harness["out_dir"])
    path = bse.study2_out_path(args.out_dir, "1ABC", args)
    with open(path, "w") as fh:
        json.dump({"schema": "rowB-stability-arm/1", "doubles": [], "config": {}}, fh)
    with pytest.raises(SystemExit, match="Refusing to reinterpret"):
        bse.run_study2_domain("TEST_HUMAN_Tsuboyama_2023_1ABC", "1ABC", args, path)


# ---------------------------------------------------------------------------
# The D-draw run itself
# ---------------------------------------------------------------------------
def test_every_draw_scores_a_byte_identical_batch_at_its_own_seed(harness):
    args = _Args(harness["out_dir"])
    art = bse.run_study2_domain(
        "TEST_HUMAN_Tsuboyama_2023_1ABC", "1ABC", args, bse.study2_out_path(harness["out_dir"], "1ABC", args)
    )
    calls = harness["calls"]
    assert len(calls) == 5
    assert [c["seed"] for c in calls] == [37, 38, 39, 40, 41]
    assert all(c["seqs"] == calls[0]["seqs"] for c in calls)  # identical sequence list
    assert all(c["k"] == 8 for c in calls)
    assert art["batch"]["sequence_list_sha256"] == bse._sha("\n".join(calls[0]["seqs"]))


def test_draw_matrix_has_one_column_per_draw_and_aligned_pairs(harness):
    args = _Args(harness["out_dir"])
    art = bse.run_study2_domain(
        "TEST_HUMAN_Tsuboyama_2023_1ABC", "1ABC", args, bse.study2_out_path(harness["out_dir"], "1ABC", args)
    )
    rows_by_draw = art["draws_rows"]
    assert len(rows_by_draw) == 5
    labels = [[r["mutant"] for r in rows] for rows in rows_by_draw]
    assert all(lab == labels[0] for lab in labels)
    a = art["analysis"]
    assert a["n_draws"] == 5
    assert a["draw_seeds"] == [37, 38, 39, 40, 41]
    assert a["reliability_icc"]["n_draws"] == 5
    assert a["reliability_icc"]["n_variants"] == a["n_pairs"]


def test_misaligned_draws_are_caught_rather_than_stacked(harness, monkeypatch):
    """A column mismatch would mix different variants into one matrix row."""
    real = bse._build_rows
    state = {"n": 0}

    def shuffled(sample, assay, f_wt, f_single, f_double, ca, dms_wt):
        rows = real(sample, assay, f_wt, f_single, f_double, ca, dms_wt)
        state["n"] += 1
        return list(reversed(rows)) if state["n"] == 3 else rows

    monkeypatch.setattr(bse, "_build_rows", shuffled)
    args = _Args(harness["out_dir"])
    with pytest.raises(RuntimeError, match="different pair ordering"):
        bse.run_study2_domain(
            "TEST_HUMAN_Tsuboyama_2023_1ABC", "1ABC", args, bse.study2_out_path(harness["out_dir"], "1ABC", args)
        )


# ---------------------------------------------------------------------------
# Analysis: draw 1 is primary, the rest are reported beside it
# ---------------------------------------------------------------------------
def _analysis(harness, **over):
    args = _Args(harness["out_dir"], **over)
    art = bse.run_study2_domain(
        "TEST_HUMAN_Tsuboyama_2023_1ABC", "1ABC", args, bse.study2_out_path(harness["out_dir"], "1ABC", args)
    )
    return art["analysis"], art


def test_primary_association_is_draw_one_alone(harness):
    a, art = _analysis(harness)
    assert a["primary_draw"] == {"index": 0, "seed": 37, "note": a["primary_draw"]["note"]}
    eps1 = [r["eps_model"] for r in art["draws_rows"][0]]
    exp = [r["eps_exp"] for r in art["draws_rows"][0]]
    assert a["primary_eps_association"]["spearman"] == pytest.approx(es.associations(eps1, exp)["spearman"])
    # ...and it is draw 1, not the mean of the five.
    mean_eps = np.mean([[r["eps_model"] for r in rows] for rows in art["draws_rows"]], axis=0)
    assert a["mean_of_draws_association"]["spearman"] == pytest.approx(es.associations(mean_eps, exp)["spearman"])


def test_all_five_per_draw_correlations_and_their_spread_are_reported(harness):
    a, _ = _analysis(harness)
    per = a["per_draw_associations"]
    assert [d["seed"] for d in per] == [37, 38, 39, 40, 41]
    assert all(set(d) >= {"draw", "seed", "spearman", "pearson", "slope"} for d in per)
    spread = a["per_draw_spearman_spread"]
    rhos = [d["spearman"] for d in per]
    assert spread["min"] == pytest.approx(min(rhos))
    assert spread["max"] == pytest.approx(max(rhos))
    assert spread["range"] == pytest.approx(max(rhos) - min(rhos))
    # Draw 1's own correlation is the primary one.
    assert per[0]["spearman"] == pytest.approx(a["primary_eps_association"]["spearman"])


def test_single_draw_icc_and_mean_of_draws_reliability_are_distinct_and_labelled(harness):
    a, _ = _analysis(harness)
    icc = a["reliability_icc"]
    if not icc.get("valid"):
        pytest.skip("synthetic panel gave a non-positive ICC; the distinction is tested in test_epistasis_stats")
    assert icc["icc_mean_of_draws"] > icc["icc"]  # Spearman-Brown: averaging D draws is more reliable
    assert icc["icc_mean_of_draws"] == pytest.approx(5 * icc["icc"] / (1 + 4 * icc["icc"]))
    assert icc["applies_to"]["icc"].startswith("the primary single-draw")
    assert "mean-of-5-draws" in icc["applies_to"]["icc_mean_of_draws"]


def test_disattenuation_is_exploratory_and_pairs_each_rho_with_its_own_reliability(harness):
    a, _ = _analysis(harness)
    dis = a["disattenuation_exploratory"]
    assert dis["status"].startswith("EXPLORATORY")
    joined = " ".join(dis["assumptions"]).lower()
    for claim in ("classical test theory", "decoding", "pearson", "noisy"):
        assert claim in joined
    icc = a["reliability_icc"]
    if not icc.get("valid"):
        pytest.skip("non-positive ICC on the synthetic panel")
    # Single-draw rho is corrected by ICC(1,1); the mean-of-draws rho by ICC(1,D). Never swapped.
    assert dis["primary_single_draw"]["reliability_used"] == pytest.approx(icc["icc"])
    assert dis["mean_of_draws"]["reliability_used"] == pytest.approx(icc["icc_mean_of_draws"])
    assert dis["primary_single_draw"]["rho_disattenuated"] == pytest.approx(
        dis["primary_single_draw"]["rho_observed"] / math.sqrt(icc["icc"])
    )


def test_full_panel_two_draw_comparison_is_distinct_from_the_legacy_subset_estimator(harness):
    """Two different 'old' numbers, for two different purposes: one varies only the number of
    draws, the other only the sample size. Neither reproduces the published 60-pair figure."""
    a, art = _analysis(harness)
    legacy = a["legacy_two_draw"]
    full, sub = legacy["full_panel_draws_1_2"], legacy["subset_n_only_same_batch"]
    assert full["n"] == a["n_pairs"]
    assert sub["n"] == min(20, a["n_pairs"])
    assert "apples-to-apples design comparison" in full["note"]
    assert "NOT a reproduction" in sub["note"]
    assert "batch composition" in sub["note"]
    assert "neither reproduces the published" in legacy["distinction"]
    # The full-panel two-draw estimate is computed on exactly the ICC's panel.
    eps = np.column_stack([[r["eps_model"] for r in rows] for rows in art["draws_rows"]])
    assert full["reliability"] == pytest.approx(es.reliability(eps[:, 0], eps[:, 1])["reliability"])


def test_meta_inputs_carry_everything_step_two_five_needs(harness):
    a, _ = _analysis(harness)
    mi = a["meta_inputs"]
    assert mi["n_pairs"] == a["n_pairs"]
    assert mi["spearman"] == pytest.approx(a["primary_eps_association"]["spearman"])
    assert mi["ci95_lo"] == pytest.approx(a["ci_residue_pair_block"]["spearman"]["lo"])
    assert mi["ci95_hi"] == pytest.approx(a["ci_residue_pair_block"]["spearman"]["hi"])
    assert "z_se_from_ci" in mi["ci_kind"]
    # The block-bootstrap interval is the one that feeds the meta-analysis, so it must be usable.
    se = es.z_se_from_ci(mi["ci95_lo"], mi["ci95_hi"])
    assert se > 0 and math.isfinite(se)


# ---------------------------------------------------------------------------
# Legacy comparability — measured, not assumed
# ---------------------------------------------------------------------------
def _legacy_artifact(path, eps_by_mutant, **cfg_over):
    cfg = {
        "n_doubles_requested": 40,
        "decoding_orders": 8,
        "sampling_seed": 0,
        "scoring_protocol": bse.SCORE_PROTOCOL_V2,
        "model_name": bse.PROTEINMPNN_MODEL_NAME,
        "proteinmpnn_rev": "deadbeef",
        "wt_reference_assumed": 0.0,
        "mpnn_seed_a": 37,
    }
    cfg.update(cfg_over)
    with open(path, "w") as fh:
        json.dump(
            {
                "schema": "rowB-stability-arm/1",
                "config": cfg,
                "doubles": [{"mutant": m, "eps_model": v} for m, v in eps_by_mutant.items()],
            },
            fh,
        )
    return path


def test_identical_scores_and_config_report_comparable(harness, tmp_path):
    a, art = _analysis(harness)
    eps1 = {r["mutant"]: r["eps_model"] for r in art["draws_rows"][0]}
    path = _legacy_artifact(os.path.join(str(tmp_path), "legacy.json"), eps1)
    v = bse.verify_legacy_comparability(eps1, path, {**art["config"], "primary_seed": 37})
    assert v["checked"] is True
    assert v["same_primary_seed"] is True
    assert v["identical_within_tol"] is True
    assert v["comparable"] is True
    assert v["n_shared_pairs"] == len(eps1)


def test_same_seed_but_different_scores_is_reported_not_waved_through(harness, tmp_path):
    """The whole point of measuring: an equal seed does not guarantee equal scores, because a
    v2 score depends on the batch the sequence was scored in."""
    a, art = _analysis(harness)
    eps1 = {r["mutant"]: r["eps_model"] for r in art["draws_rows"][0]}
    perturbed = {m: v + 1e-3 for m, v in eps1.items()}
    path = _legacy_artifact(os.path.join(str(tmp_path), "legacy.json"), perturbed)
    v = bse.verify_legacy_comparability(eps1, path, {**art["config"], "primary_seed": 37})
    assert v["same_primary_seed"] is True
    assert v["identical_within_tol"] is False
    assert v["comparable"] is False
    assert v["max_abs_diff"] == pytest.approx(1e-3)
    assert "investigate before treating" in v["note"]


def test_differing_config_is_named_field_by_field(harness, tmp_path):
    a, art = _analysis(harness)
    eps1 = {r["mutant"]: r["eps_model"] for r in art["draws_rows"][0]}
    path = _legacy_artifact(
        os.path.join(str(tmp_path), "legacy.json"), eps1, n_doubles_requested=300, decoding_orders=32
    )
    v = bse.verify_legacy_comparability(eps1, path, {**art["config"], "primary_seed": 37})
    assert v["comparable"] is False
    assert set(v["config_fields_differing"]) == {"n_doubles_requested", "decoding_orders"}
    assert "not the same" in v["note"]


def test_absent_legacy_artifact_is_not_an_error(harness, tmp_path):
    a, art = _analysis(harness)
    eps1 = {r["mutant"]: r["eps_model"] for r in art["draws_rows"][0]}
    v = bse.verify_legacy_comparability(eps1, os.path.join(str(tmp_path), "nope.json"), art["config"])
    assert v["checked"] is False
    assert "not checked" in v["note"]


def test_no_shared_mutants_is_reported_as_incomparable(harness, tmp_path):
    a, art = _analysis(harness)
    eps1 = {r["mutant"]: r["eps_model"] for r in art["draws_rows"][0]}
    path = _legacy_artifact(os.path.join(str(tmp_path), "legacy.json"), {"Q99Z:W88Y": 0.1})
    v = bse.verify_legacy_comparability(eps1, path, {**art["config"], "primary_seed": 37})
    assert v["n_shared_pairs"] == 0
    assert v["comparable"] is False
    assert "different samples" in v["note"]


def test_run_attaches_legacy_comparability_to_the_analysis(harness):
    a, _ = _analysis(harness)
    assert "legacy_comparability" in a
    assert a["legacy_comparability"]["checked"] is False  # none present in the temp dir


# ---------------------------------------------------------------------------
# No cross-domain pooling happens in the harness
# ---------------------------------------------------------------------------
def test_harness_does_not_pool_across_domains(harness):
    a, _ = _analysis(harness)
    forbidden = {"meta_analysis", "pooled", "prediction_interval", "tau2", "clustered_sign_test"}
    assert forbidden.isdisjoint(set(a))


# ---------------------------------------------------------------------------
# The command-line entry point itself
# ---------------------------------------------------------------------------
def test_cli_module_executes_top_to_bottom():
    """Regression: every other test in this file IMPORTS the module, which defines all names
    regardless of their order. Running it as `__main__` does not -- `main()` executes where it
    is called, so anything defined below that call site does not exist yet. The Study 2 code
    was appended after the `if __name__` block and the first real run died with
    `NameError: STUDY2_PRIMARY_SEED`. This exercises the CLI path, which no mocked test can.

    The flag chosen exits before any scoring, so this needs no weights, GPU or parquet.
    """
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-m", "benchmarks.benchmark_score_only_epistasis", "--arm", "study2", "--draws", "2"],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        capture_output=True,
        text=True,
        timeout=180,
    )
    combined = proc.stdout + proc.stderr
    assert "NameError" not in combined, combined[-2000:]
    assert "Traceback" not in combined, combined[-2000:]
    assert proc.returncode == 1
    assert "--draws must be >= 3" in combined
