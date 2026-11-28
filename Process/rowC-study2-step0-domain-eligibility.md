# Row C Study 2, step 2.0 — domain eligibility

**Date:** 2026-11-28
**Companions:** `research_plan/rowC-reliability-generalization.md` (the pre-registration, Study 2
and amendment A2), `Process/rowC-study1-reliability-generalization.md` (Study 1),
`Process/rowB-step2-stability-arm.md` (the three-domain result this generalizes).

## What this was

Study 2's primary estimand is a random-effects **prediction interval** for the epistasis
association on a new domain. Which domains enter it is therefore part of the pre-registration,
not an analysis choice, so the eligibility pass is computed and committed before any
association. This step did that, and re-derived the candidate pool from the data instead of
inheriting it.

**Answers, up front.**

1. **X-ray stratum (primary): 11 domains, not the 12 the plan predicted.** `1R69` fails the
   data bar, not the structural one — amendment A2. Everything else in the plan's X-ray list
   stands.
2. **Solution NMR stratum (secondary): 32 domains**, exactly as predicted.
3. **The inherited candidate pool was sound.** Re-deriving 45 candidates from the parquet
   reproduces `screen_backbones.TSUBOYAMA` code for code.
4. **2O2W excluded** as the plan declared, on its header method (powder diffraction).

## 1. The rule as run

| | |
|---|---|
| Pool | every `Tsuboyama_2023` assay in the ProteinGym parquet — 64 |
| Prescreen | ≥ 300 **raw** two-substitution rows → 45 |
| Data bar | ≥ 300 **usable** doubles, certified by `load_assay` |
| Structure | `target_seq` in a single gap-free chain of standard residues |
| Length | ≤ 80 |
| Primary stratum | X-ray diffraction, resolution ≤ 2.7 Å |
| Secondary stratum | solution NMR, model 0 — reported beside the primary, never pooled |
| Excluded | any other method |

Artifact: `benchmarks/study2_domain_eligibility_d300_res2.7_L80.{json,md}` — all 45 records
with every fact and every rejection reason, plus the 64-assay pool derivation and the
cross-check.

## 2. The correction: 11 X-ray domains, and why the plan said 12

`RPC1_BP434_Tsuboyama_2023_1R69` has **335 raw doubles but 279 usable**. 56 doubles lose a
constituent single mutant, and without both singles the four-term epistasis contrast cannot be
evaluated at all — so they are not doubles this study can use. 279 < 300, the pre-registered
bar, so 1R69 is out.

The mechanism of the error is worth recording because it is a *join* that was never made.
`screen_backbones.py` screens **structure** over a pool that had already been filtered on
**raw** doubles. Nothing in that path ever asked for usable doubles per domain, so the count of
12 was structure-eligibility ∩ raw-doubles, which is not the pre-registered rule. This step is
the first time both halves were evaluated on the same record — which is precisely what step 2.0
exists to do, and the reason it was worth running before any scoring rather than discovering it
mid-run.

The bar was not moved to rescue 1R69. It is pre-registered, 1R69 is genuinely short of usable
doubles, and lowering a threshold after seeing which domain it excludes is the forking path this
pre-registration exists to close. 1R69 also carries no continuity obligation — Row B's three
published domains are 4G3O, 3DKM and 3L1X, all three of which qualify.

## 3. The 11 X-ray domains (primary stratum)

| dms_id | PDB | L | usable doubles | res (Å) |
|---|---|--:|--:|--:|
| AMFR_HUMAN | 4G3O | 47 | 2103 | 1.60 |
| BBC1_YEAST | 1TG0 | 64 | 896 | 0.97 |
| EPHB2_HUMAN | 1F0M | 66 | 721 | 2.20 |
| HECD1_HUMAN | 3DKM | 72 | 4288 | 1.60 |
| RCRO_LAMBD | 1ORC | 63 | 1083 | 1.54 |
| SPA_STAAU | 1LP1 | 55 | 1070 | 2.30 |
| SPTN1_CHICK | 1TUD | 60 | 2068 | 1.77 |
| TNKS2_HUMAN | 5JRT | 59 | 361 | 1.53 |
| UBE4B_HUMAN | 3L1X | 69 | 2370 | 2.60 |
| UBR5_HUMAN | 1I2T | 58 | 359 | 1.04 |
| VILI_CHICK | 1YU5 | 65 | 1305 | 1.40 |

All three of Row B's published domains (4G3O, 3DKM, 3L1X) are in, so Study 2 nests the earlier
result rather than replacing it. The 32 NMR domains are listed in the artifact.

**The doubles bar is near-binding for several domains.** 1I2T (359), 5JRT (361) in the X-ray
stratum and 1GYZ (340), 2KWH (357), 2LCL (357), 1PSE (360), 2MI6 (361) in the NMR stratum all
sit within ~20% of the 300 floor. The study samples 300 doubles per domain, so these domains
have almost no sampling slack: their 300 is very nearly their whole usable set. That is not a
defect — it is the bar doing its job — but it means the per-domain block bootstrap on those
domains resamples a near-census, and a future decision to raise the bar would cost the X-ray
stratum two of its eleven domains.

## 4. Pool re-derivation — the inherited list checks out

The plan's candidate pool arrived as a hardcoded list of 45 PDB codes in
`screen_backbones.TSUBOYAMA` with no recorded derivation. Re-deriving it: 64 `Tsuboyama_2023`
assays in the parquet, 45 with ≥ 300 raw two-substitution rows, and the resulting code set
**agrees with the inherited list exactly** — no additions, no removals. All 45 are also ≤ 80
residues, so the length cap is not binding anywhere in this corpus.

The `dms_id → PDB` mapping is read off the ID suffix rather than a hand table, so it cannot
drift. One trap found while testing it: the bare "trailing 4-character token" pattern also
matches the publication year, so an ID ending `_Tsuboyama_2023` with no code would have yielded
`"2023"` and sent the screen fetching a nonexistent PDB entry. The regex is anchored on the
preceding year, and the case is a test.

The prescreen deliberately counts **raw** doubles, which is an upper bound on usable doubles, so
it can only ever drop an assay that was going to fail the real bar anyway — no eligible domain
can be lost to it. That is what makes it safe to avoid a full validating load of all 64 assays
(the full `load_assay` path re-reads the parquet per assay; 45 of them take ~2 min).

## 5. Deviation from the step plan, and why

The plan said this step would reuse `screen_backbones.screen()` for structural facts. It
reuses `pdb_metadata` and writes its own chain scan instead, for one reason: `screen()` reports
the longest fragment of the **first** protein chain, while the rule asks whether `target_seq`
sits in a single gap-free chain — which need not be chain 0. A domain whose DMS sequence lives
in a later chain would have been rejected by `screen()` for a reason that has nothing to do with
its eligibility.

In this corpus the distinction turns out not to bind — every match is in chain 0 — but the
screen now records `match_chain_index` and, if a match were ever found outside chain 0, rejects
it with the explicit reason that `trim_pdb_to_dms` reads chain 0. That is a stated harness
limitation rather than an invisible drop. Neither existing screen was modified, so Study 1's
committed artifacts keep reproducing.

## 6. Limitations

- **One lab, one technology.** All 43 eligible domains are Tsuboyama 2023 stability ΔΔG,
  37–72 aa. This step expands protein variety, not assay variety; assay-family generalization
  stays open and is tracked as a follow-up, exactly as the pre-registration states.
- **Eligibility is not quality.** A domain passing this screen has enough usable doubles and a
  clean backbone. Nothing here says its DMS measurements are good or its structure is a fair
  model of the assayed construct.
- **NMR model 0 is conventional and arbitrary.** Carried forward from the pre-registration; the
  ensemble spread is information this design discards.
- **The `DMS(WT) = 0` convention is unverified**, unchanged from Row B. Every primary readout is
  invariant to the offset by construction.
- **Resolution is a fixed property of a backbone**, so it adds no draw-axis variance and cannot
  affect a reliability estimate; it can only bias an association systematically. Recorded per
  domain so it can be checked as a covariate.

## 7. Artifacts and provenance

- `benchmarks/screen_study2_domains.py` — the harness. `--dry-run` prints the table and writes
  nothing; artifacts are parameter-stamped (`d300_res2.7_L80`) and overwrite-guarded, so a run
  at a different bar cannot land on this one's name.
- `benchmarks/study2_domain_eligibility_d300_res2.7_L80.{json,md}` — the rule, the 64-assay pool
  derivation, the inherited-list cross-check, and all 45 joined records with per-domain
  exclusion breakdowns.
- `tests/test_study2_screen.py` — 29 tests, all pure: stratum assignment across methods and the
  resolution cap, every rejection branch of the rule, inclusivity of both bars, the
  later-chain case, multi-reason accumulation, and the year-vs-PDB-code regex trap. No parquet,
  no network, no weights.
- Unchanged: `benchmarks/screen_backbones.py`, `benchmarks/benchmark_score_only_epistasis.py`
  (`load_assay`, `pdb_metadata` and `_fetch_pdb` are reused, not modified).

## Next

Step 2.1 — `epistasis_stats.meta_analyze`: random-effects pooling on Fisher-z returning the
pooled mean, τ², I², CI and the **prediction interval** that is Study 2's primary estimand. Pure
statistics, testable on synthetic data, no scoring.

Then 2.2 (domain-clustered sign test, superseding Row B's anti-conservative 20/24 pooled
result), 2.3 (D-draw support and quota removal in the epistasis harness), 2.4 (run the 11-domain
X-ray stratum, then the NMR stratum), 2.5 (analysis and write-up).

With 11 primary domains against a compute budget of ~2 h for the stratum, the plan's
"select at random among qualifiers under a recorded seed if more qualify than the budget allows"
rule does not bind for X-ray: all 11 run. It may bind for the 32-domain NMR stratum, and that
decision belongs to step 2.3.
