"""Row C Study 2, step 2.5 — cross-domain aggregation.

The inferential step. Everything before this was per-domain: this is where the question
"does the model-vs-experiment epistasis association generalize to the NEXT protein" is
actually answered, and the answer is a random-effects PREDICTION interval, not a pooled
confidence interval.

Two estimators, both from `benchmarks/epistasis_stats.py`, run on each stratum separately
and never pooled across strata:

  * `meta_analyze` over the per-domain Spearman correlations on the Fisher-z scale, with each
    domain's standard error taken from its residue-pair block-bootstrap interval via
    `z_se_from_ci`. Primary output: tau^2 (between-domain variance), the Hartung-Knapp
    confidence interval for the mean, and the Higgins-Thompson-Spiegelhalter prediction
    interval for a new domain.
  * `clustered_sign_test` over the per-position-pair correlations with the DOMAIN as the
    cluster, superseding Row B's unclustered 24-pair sign test.

Pre-registered screens applied here, from amendment A3: a domain enters the meta-analysis
only with >= 3 residue-pair blocks AND a block-bootstrap interval strictly inside (-1, 1).
The screen applies to the meta-analysis ONLY -- it exists because a degenerate interval gives
a zero or undefined standard error, and the sign test consumes no standard errors, so it runs
on every domain in the stratum.

No scoring happens here. This reads committed artifacts and writes one analysis artifact.
"""

import argparse
import json
import math
import os
import sys
from typing import Dict, List

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import epistasis_stats as es  # noqa: E402
from _artifacts import guard_overwrite, stamped_path  # noqa: E402

SCHEMA = "rowC-study2-aggregation/1"
MIN_BLOCKS = 3  # amendment A3, clause 1
STRATA = ("xray", "nmr")
PRIMARY_STRATUM = "xray"


def index_path(stratum: str, n: int = 300, k: int = 8, d: int = 5, seeds: str = "37-41") -> str:
    return os.path.join(_HERE, f"score_only_epistasis_study2_{stratum}_index_n{n}_k{k}_d{d}_s{seeds}_v2.json")


def _artifact_path(raw: str) -> str:
    """Index entries may hold a bare filename; resolve against this directory."""
    return raw if os.path.exists(raw) else os.path.join(_HERE, os.path.basename(raw))


def load_stratum(stratum: str, **stamp) -> List[Dict]:
    """Per-domain records: correlations, block-bootstrap bounds, block count, per-pair values."""
    path = index_path(stratum, **stamp)
    if not os.path.exists(path):
        raise SystemExit(f"missing stratum index: {path}\nRun step 2.4 for stratum={stratum} first.")
    idx = json.load(open(path))
    out = []
    for e in idx["domains"]:
        a = json.load(open(_artifact_path(e["artifact"])))["analysis"]
        mi = e["meta_inputs"]
        out.append(
            {
                "pdb_code": e["pdb_code"],
                "dms_id": e["dms_id"],
                "rho": a["primary_eps_association"]["spearman"],
                "rho_mean_of_draws": a["mean_of_draws_association"]["spearman"],
                "n_pairs": a["n_pairs"],
                "n_blocks": a["n_residue_pair_groups"],
                "block_lo": mi["ci95_lo"],
                "block_hi": mi["ci95_hi"],
                "indiv_lo": a["ci_individual_double"]["spearman"]["lo"],
                "indiv_hi": a["ci_individual_double"]["spearman"]["hi"],
                "icc_single_draw": a["reliability_icc"]["icc"],
                "per_pair_spearman": [p["spearman"] for p in a["within_residue_pair"]["pairs"]],
            }
        )
    return out


def screen_for_meta(records: List[Dict], min_blocks: int = MIN_BLOCKS) -> Dict:
    """Amendment A3. Returns the kept records and every exclusion with its named reason."""
    kept, excluded = [], []
    for r in records:
        reasons = []
        if r["n_blocks"] < min_blocks:
            reasons.append(f"only {r['n_blocks']} residue-pair block(s), A3 requires >= {min_blocks}")
        lo, hi = r["block_lo"], r["block_hi"]
        if not (math.isfinite(lo) and math.isfinite(hi)):
            reasons.append("non-finite block-bootstrap bound")
        elif abs(lo) >= 1.0 or abs(hi) >= 1.0:
            reasons.append(f"block-bootstrap interval touches the boundary: [{lo:.4f}, {hi:.4f}]")
        elif hi <= lo:
            reasons.append(f"non-positive interval width: [{lo:.4f}, {hi:.4f}]")
        (excluded if reasons else kept).append({**r, "exclusion_reasons": reasons} if reasons else r)
    return {"kept": kept, "excluded": excluded, "min_blocks": min_blocks}


def _meta(records: List[Dict], se_source: str, effect: str = "rho", method: str = "reml") -> Dict:
    """Run meta_analyze over `records`, taking standard errors from `se_source`."""
    effects, ses, labels = [], [], []
    for r in records:
        if se_source == "block_bootstrap":
            se = es.z_se_from_ci(r["block_lo"], r["block_hi"])
        elif se_source == "individual_double":
            se = es.z_se_from_ci(r["indiv_lo"], r["indiv_hi"])
        elif se_source == "textbook_n":
            se = es.z_se_from_n(int(r["n_pairs"]))
        else:
            raise ValueError(f"unknown se_source {se_source!r}")
        if not (math.isfinite(se) and se > 0):
            raise ValueError(f"{r['pdb_code']}: se={se} from {se_source} is not usable")
        effects.append(r[effect])
        ses.append(se)
        labels.append(r["pdb_code"])
    out = es.meta_analyze(effects, ses, labels=labels, method=method)
    out["se_source"] = se_source
    out["effect_field"] = effect
    return out


def _sign_test(records: List[Dict]) -> Dict:
    """Per-position-pair correlations, clustered by domain. No A3 screen: no standard errors."""
    values, clusters = [], []
    for r in records:
        for v in r["per_pair_spearman"]:
            if math.isfinite(v):
                values.append(v)
                clusters.append(r["pdb_code"])
    out = es.clustered_sign_test(values, clusters)
    out["n_domains_contributing"] = len(set(clusters))
    out["screen"] = (
        "none -- amendment A3 screens the meta-analysis only, because it exists to remove "
        "degenerate STANDARD ERRORS and this test consumes none."
    )
    return out


def analyze_stratum(stratum: str, **stamp) -> Dict:
    records = load_stratum(stratum, **stamp)
    screen = screen_for_meta(records)
    kept = screen["kept"]

    res = {
        "stratum": stratum,
        "is_primary": stratum == PRIMARY_STRATUM,
        "n_domains_scored": len(records),
        "n_domains_in_meta": len(kept),
        "screen": {
            "rule": ("amendment A3: >= 3 residue-pair blocks AND a block-bootstrap interval strictly inside (-1, 1)"),
            "excluded": [
                {
                    "pdb_code": r["pdb_code"],
                    "rho": r["rho"],
                    "n_blocks": r["n_blocks"],
                    "block_ci": [r["block_lo"], r["block_hi"]],
                    "reasons": r["exclusion_reasons"],
                }
                for r in screen["excluded"]
            ],
        },
    }

    if len(kept) < 3:
        res["primary"] = {
            "valid": False,
            "reason": f"only {len(kept)} domains survive the A3 screen; meta_analyze refuses k < 3",
        }
    else:
        res["primary"] = _meta(kept, "block_bootstrap")

    # Declared sensitivities. Each changes exactly one choice.
    sens = {}
    if len(kept) >= 3:
        sens["dl_instead_of_reml"] = _meta(kept, "block_bootstrap", method="dl")
        sens["mean_of_5_draws_effect"] = _meta(kept, "block_bootstrap", effect="rho_mean_of_draws")
    try:
        sens["all_domains_individual_double_se"] = _meta(records, "individual_double")
    except ValueError as exc:
        sens["all_domains_individual_double_se"] = {"valid": False, "reason": str(exc)}
    try:
        sens["all_domains_textbook_se"] = _meta(records, "textbook_n")
        sens["all_domains_textbook_se"]["warning"] = (
            "z_se_from_n assumes independent doubles. Declared sensitivity only -- it misbooks "
            "within-domain dependence as between-domain heterogeneity, corrupting tau^2 and I^2."
        )
    except ValueError as exc:
        sens["all_domains_textbook_se"] = {"valid": False, "reason": str(exc)}
    res["sensitivities"] = sens

    res["sign_test"] = _sign_test(records)
    res["descriptive"] = {
        "rho_all_domains": sorted((r["pdb_code"], r["rho"]) for r in records),
        "icc_single_draw_min": min(r["icc_single_draw"] for r in records),
        "icc_single_draw_max": max(r["icc_single_draw"] for r in records),
    }
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Row C Study 2 step 2.5 — cross-domain aggregation")
    ap.add_argument("--n-doubles", type=int, default=300)
    ap.add_argument("--decoding-orders", type=int, default=8)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--seed-tag", default="37-41")
    ap.add_argument("--out-dir", default=_HERE)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    stamp = dict(n=args.n_doubles, k=args.decoding_orders, d=args.draws, seeds=args.seed_tag)
    out = {
        "schema": SCHEMA,
        "config": {**stamp, "min_blocks": MIN_BLOCKS, "primary_stratum": PRIMARY_STRATUM},
        "note": (
            "Strata are analysed separately and never pooled. X-ray is primary by "
            "pre-registration, fixed before any of these numbers existed."
        ),
        "strata": {},
    }
    for s in STRATA:
        out["strata"][s] = analyze_stratum(s, **stamp)

    path = stamped_path(
        args.out_dir,
        "study2_aggregation",
        "json",
        n=args.n_doubles,
        k=args.decoding_orders,
        d=args.draws,
        s=args.seed_tag,
    )
    guard_overwrite(path, args.force)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {path}")

    for s in STRATA:
        r = out["strata"][s]
        p = r["primary"]
        tag = "PRIMARY" if r["is_primary"] else "secondary"
        print(f"\n=== {s} ({tag}) — {r['n_domains_in_meta']}/{r['n_domains_scored']} domains in meta")
        if not p.get("valid", True):
            print(f"  meta: INVALID — {p['reason']}")
        else:
            print(f"  mean rho           {p['rho_mean']:+.4f}  {p['rho_mean_kind']}")
            print(f"  CI95 (HKSJ)        [{p['ci95_rho'][0]:+.4f}, {p['ci95_rho'][1]:+.4f}]")
            print(f"  PI95 (HTS)         [{p['pi95_rho'][0]:+.4f}, {p['pi95_rho'][1]:+.4f}]  <-- primary estimand")
            print(f"  tau2               {p['tau2']:.5f}   I2 {100 * p['i2']:.1f}%   Q p={p['q_pvalue']:.4f}")
            print(f"  CI excludes zero   {p['ci95_excludes_zero']}")
            print(f"  PI lower positive  {p['pi95_lower_positive']}")
            print(f"  generalizable      {p['generalizable']}")
            if "small_k_caveat" in p:
                print(f"  CAVEAT: {p['small_k_caveat']}")
        st = r["sign_test"]
        if st.get("valid", True):
            print(
                f"  sign test: k={st['k_clusters']} clusters, n={st['n_units']} pairs, "
                f"p_cluster={st['p_cluster_signflip']:.5f} (floor {st['min_attainable_p']:.2g}, "
                f"exact={st['exact']}), p_naive={st['p_naive_sign']:.2g}, "
                f"positive {st['n_positive']}/{st['n_nonzero']}"
            )
        else:
            print(f"  sign test: INVALID — {st.get('reason')}")


if __name__ == "__main__":
    main()
