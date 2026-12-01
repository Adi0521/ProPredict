# Row C Study 2, step 2.4b — the solution-NMR stratum run

**Date:** 2026-12-01
**Companions:** `research_plan/rowC-reliability-generalization.md` (Study 2, amendment A3),
`Process/rowC-study2-step4-xray-run.md` (the primary stratum),
`Process/rowC-study2-step0-domain-eligibility.md` (the 11 + 32 domains),
`Process/rowC-study2-step3-harness.md` (the D-draw harness).

## What this was

The secondary stratum: all **32** eligible solution-NMR domains at K = 8, D = 5 draws
(seeds 37–41), 300 doubles each, model 0 of each ensemble. Launched after the X-ray run and
written up separately because the two strata are **never pooled** — the pre-registration fixes
X-ray as primary, and that was fixed before any of these numbers existed.

The cap did not bind: `stratum=nmr qualifying=32 selected=32`.

This is also the first time the NMR path has touched a real ensemble. `trim_pdb_to_dms` takes
model 0, which step 2.3 flagged as conventional and arbitrary and untested. These 32 structures
carry **9 to 50 models** (median 20), so taking model 0 discards 8 to 49 equally-valid
experimental models per domain. Section 2 is about what that cost — which turned out to be
nothing measurable.

## 1. Per-domain results

`†` marks a domain excluded from the primary meta-analysis by amendment A3 (fewer than 3
residue-pair blocks).

| code | assay | models | len | blocks | ρ draw 1 | mean-of-5 | draw range | block-bootstrap CI | ICC(1,1) | ICC(1,5) | within-pair |
|---|---|--:|--:|--:|--:|--:|--:|---|--:|--:|--:|
| `2KRU` † | BCHB_CHLTE | 20 | 52 | 2 | +0.723 | +0.681 | 0.184 | [+0.352, +0.723] | 0.865 | 0.970 | 2/2 |
| `1K1V` † | MAFG_MOUSE | 20 | 41 | 2 | +0.709 | +0.711 | 0.009 | [+0.187, +0.709] | 0.997 | 0.999 | 2/2 |
| `1UZC` | PR40A_HUMAN | 23 | 63 | 3 | +0.689 | +0.686 | 0.040 | [-0.194, +0.746] | 0.984 | 0.997 | 2/3 |
| `2WQG` † | THO1_YEAST | 25 | 41 | 2 | +0.689 | +0.693 | 0.049 | [+0.057, +0.689] | 0.984 | 0.997 | 2/2 |
| `2MI6` † | NUSG_MYCTU | 10 | 55 | 1 | +0.687 | +0.670 | 0.047 | [+0.687, +0.687] | 0.981 | 0.996 | 1/1 |
| `2JVD` | YNZC_BACSU | 20 | 39 | 5 | +0.665 | +0.679 | 0.033 | [+0.211, +0.754] | 0.985 | 0.997 | 4/5 |
| `2BTT` | MYO3_YEAST | 20 | 61 | 8 | +0.651 | +0.655 | 0.043 | [+0.315, +0.784] | 0.986 | 0.997 | 8/8 |
| `2K28` | CBX4_HUMAN | 20 | 50 | 5 | +0.639 | +0.653 | 0.023 | [-0.109, +0.740] | 0.988 | 0.998 | 3/5 |
| `2KVT` | YAIA_ECOLI | 20 | 52 | 4 | +0.634 | +0.637 | 0.041 | [+0.411, +0.802] | 0.972 | 0.994 | 3/3 |
| `1PV0` | SDA_BACSU | 25 | 44 | 6 | +0.633 | +0.610 | 0.039 | [+0.123, +0.821] | 0.989 | 0.998 | 4/6 |
| `2LHR` | ISDH_STAAW | 20 | 55 | 3 | +0.574 | +0.571 | 0.015 | [+0.257, +0.707] | 0.989 | 0.998 | 3/3 |
| `6ACV` | MBD11_ARATH | 20 | 66 | 3 | +0.556 | +0.538 | 0.114 | [+0.192, +0.629] | 0.970 | 0.994 | 3/3 |
| `2MXD` | POLG_PESV | 20 | 53 | 13 | +0.545 | +0.571 | 0.079 | [+0.345, +0.657] | 0.935 | 0.986 | 8/10 |
| `2L7M` | PITX2_HUMAN | 20 | 52 | 3 | +0.470 | +0.490 | 0.020 | [+0.278, +0.515] | 0.948 | 0.989 | 3/3 |
| `1GYZ` † | RL20_AQUAE | 20 | 59 | 1 | +0.467 | +0.423 | 0.207 | [+0.467, +0.467] | 0.857 | 0.968 | 1/1 |
| `1UFM` | CSN4_MOUSE | 20 | 72 | 6 | +0.416 | +0.449 | 0.114 | [+0.021, +0.668] | 0.974 | 0.995 | 6/6 |
| `1V1C` | OBSCN_HUMAN | 20 | 65 | 6 | +0.414 | +0.394 | 0.080 | [+0.122, +0.657] | 0.958 | 0.991 | 5/6 |
| `2KWH` † | RBP1_HUMAN | 50 | 52 | 1 | +0.397 | +0.429 | 0.115 | [+0.397, +0.397] | 0.927 | 0.985 | 1/1 |
| `2L9R` | NKX31_HUMAN | 20 | 61 | 4 | +0.381 | +0.403 | 0.048 | [-0.037, +0.526] | 0.952 | 0.990 | 2/4 |
| `2MYX` † | CUE1_YEAST | 20 | 52 | 2 | +0.331 | +0.279 | 0.106 | [+0.331, +0.621] | 0.965 | 0.993 | 2/2 |
| `5UBS` † | SPG2_STRSG | 10 | 56 | 2 | +0.277 | +0.285 | 0.045 | [+0.263, +0.508] | 0.976 | 0.995 | 2/2 |
| `2N88` † | SR43C_ARATH | 9 | 48 | 2 | +0.268 | +0.259 | 0.122 | [-0.112, +0.268] | 0.982 | 0.996 | 1/2 |
| `1W4G` | ODP2_GEOSE | 20 | 44 | 3 | +0.255 | +0.248 | 0.065 | [+0.028, +1.000] | 0.960 | 0.992 | 2/2 |
| `2D1U` † | FECA_ECOLI | 20 | 72 | 2 | +0.254 | +0.264 | 0.020 | [+0.055, +0.422] | 0.987 | 0.997 | 2/2 |
| `2AMI` | CATR_CHLRE | 20 | 72 | 3 | +0.229 | +0.227 | 0.051 | [+0.101, +0.456] | 0.939 | 0.987 | 3/3 |
| `1O6X` † | CBPA2_HUMAN | 20 | 72 | 2 | +0.214 | +0.262 | 0.271 | [+0.139, +0.291] | 0.866 | 0.970 | 2/2 |
| `1WCL` † | NUSA_ECOLI | 19 | 69 | 2 | +0.183 | +0.164 | 0.205 | [-0.198, +0.770] | 0.831 | 0.961 | 1/2 |
| `1E0L` † | TCRG1_MOUSE | 10 | 37 | 2 | +0.118 | +0.152 | 0.081 | [+0.118, +0.483] | 0.976 | 0.995 | 2/2 |
| `2LCL` † | RFAH_ECOLI | 20 | 55 | 1 | +0.089 | +0.087 | 0.054 | [+0.089, +0.089] | 0.987 | 0.997 | 1/1 |
| `2LO1` | DNJA1_HUMAN | 20 | 65 | 3 | +0.061 | +0.001 | 0.090 | [-0.209, +0.589] | 0.981 | 0.996 | 2/3 |
| `1PSE` † | PSAE_PICP2 | 10 | 68 | 1 | -0.091 | -0.067 | 0.161 | [-0.091, -0.091] | 0.933 | 0.986 | 0/1 |
| `2M0Y` | DOCK1_MOUSE | 20 | 66 | 5 | -0.329 | -0.292 | 0.129 | [-0.642, +0.176] | 0.962 | 0.992 | 2/5 |
All 32 ICC estimates are `valid: true`. Every domain completed all five draws; no reruns.

## 2. Finding 1 — the secondary stratum is stronger than the primary, which is backwards

| | X-ray (primary, k=11) | solution NMR (k=32) |
|---|--:|--:|
| median ρ, draw 1 | +0.272 | **+0.415** |
| range | −0.070 … +0.687 | −0.329 … +0.723 |
| positive | 9/11 | **30/32** |
| ICC(1,1) | 0.904 … 0.982 | 0.831 … 0.997 (median 0.973) |
| ICC(1,5) | 0.979 … 0.996 | 0.961 … 0.999 (median 0.995) |
| median draw range of ρ | 0.090 | **0.060** |
| within-pair positive | 40/48 (83%) | 85/103 (83%) |

The stratum that exists to be *discounted* has the higher median association, more consistently
positive domains, and **more** draw-to-draw stability than the primary one. That is the opposite
of what the stratification was built to guard against: a solution-NMR ensemble has no
resolution, model 0 is an arbitrary pick, and the pre-registration separates the strata precisely
because that was expected to degrade the backbone and so the association.

Three things stop this from being promoted:

1. **X-ray stays primary.** It was designated before any number existed. Swapping the headline
   now, on the basis of these numbers, is the exact move pre-registration prevents.
2. **The strata are not comparable samples.** They are different proteins, not the same proteins
   solved two ways. A domain is in one stratum or the other by how its structure was determined,
   which is correlated with its size, fold class and flexibility. There is no paired comparison
   here, so "NMR scores better" cannot be read as "NMR backbones are better inputs."
3. **The 32 are not 32 independent tests of the method** any more than the 11 are. That is what
   step 2.5's τ² is for, and it is not computed here.

What it does rule out is a specific worry: that model-0 selection is a silent, serious error
source. On 32 ensembles with a median of 20 models each, reliability is as high as the X-ray
stratum's or higher (median ICC(1,1) 0.973 against 0.904–0.982), and the association does not
collapse. Whatever model 0 costs, it is smaller than the between-domain spread.

The two negatives are `1PSE` (−0.091, 1 block, excluded by A3) and `2M0Y` (−0.329, 5 blocks,
**included**). `2M0Y` is the strongest negative association in either stratum and it survives
the block rule, so it will pull on the pooled estimate rather than being quietly screened out.

## 3. Finding 2 — the draw instability is milder here, but 1O6X still exceeds its own effect

Median draw range of ρ is **0.060** against the X-ray stratum's 0.090, and **no NMR domain
flips sign** between draw 1 and the five-draw mean (the X-ray stratum had `1LP1`: +0.007 →
−0.057).

The worst case is still disqualifying for a single-draw reading:

| domain | ρ draw 1 | draw range | ICC(1,1) |
|---|--:|--:|--:|
| `1O6X` | +0.214 | **0.271** | 0.866 |
| `1GYZ` | +0.467 | 0.207 | 0.857 |
| `1WCL` | +0.183 | 0.205 | 0.831 |

`1O6X`'s spread across decoding draws is **larger than its point estimate** — any one draw of it
is close to uninformative about the magnitude it is reporting.

A weak internal consistency check falls out of this: the **four largest draw ranges are exactly
the four lowest ICC(1,1) values** in the stratum, reordered — `1O6X` (0.271 range, ICC 0.866),
`1GYZ` (0.207, 0.857), `1WCL` (0.205, 0.831), `2KRU` (0.184, 0.865), against a stratum median
ICC of 0.973. Reliability and association instability track each other at the bottom of the
range, as they should, even though §2 of the step-2.4 write-up showed high reliability does not
*guarantee* stability at the top.

So the D ≥ 3 amendment holds on association in both strata, and the X-ray stratum's lesson
(§2 of the step-2.4 write-up) is not an artifact of its small k.

## 4. Finding 3 — block degeneracy is far worse here, and it set the A3 threshold

Residue-pair block counts, sorted:

```
X-ray  (11):  1  1  2  3  3  3  4  7  8  9 16
NMR    (32):  1  1  1  1  1  2  2  2  2  2  2  2  2  2  2  3  3  3  3  3  3  3  4  4  5  5  5  6  6  6  8 13
```

Median 3, and **24 of 32 have fewer than 5**. Five have exactly one block (`2MI6 1GYZ 2KWH
2LCL 1PSE`) and therefore a zero-width interval, which `z_se_from_ci` turns into a standard
error of zero and `meta_analyze` refuses.

Two further symptoms of the same problem, both visible in the table:

- **The point estimate sits *on* an interval endpoint in 11 of 32 domains** (2 of 11 in X-ray).
  A percentile bootstrap over 2 or 3 blocks has so few distinct resamples that the observed
  statistic is itself a percentile.
- **`1W4G`'s upper bound is exactly +1.000.** With 3 blocks, one resample draws the same block
  three times and the within-block correlation saturates.

This is the bootstrap behaving correctly on insufficient units, not a bug. **Amendment A3** was
written against these counts: a domain needs **≥3 blocks** to enter the primary meta-analysis.

| threshold | X-ray k | NMR k | principle |
|---|--:|--:|---|
| ≥2 | 9 | 27 | drops only exact degeneracy; 3 distinct resamples is not an interval |
| **≥3** | **8** | **17** | smallest count giving a non-degenerate resampling distribution |
| ≥5 | 4 | 8 | **rejected** — leaves X-ray below the k<5 caveat, near Row B's k=3 failure |

An earlier working recommendation of ≥5 was wrong and is retracted in A3: it leaves the primary
stratum at k = 4, one domain from the regime whose inestimable τ² is the entire reason Study 2
exists. A screening rule that destroys the estimand cannot be the rule that protects it.

**The threshold was not chosen blind**, and A3 records that. Effect on the medians:

| stratum | all domains | at ≥3 blocks | excluded |
|---|--:|--:|--:|
| X-ray | +0.272 (k=11) | **+0.265 (k=8)** | +0.304 (k=3) |
| NMR | +0.415 (k=32) | **+0.545 (k=17)** | +0.277 (k=15) |

The primary stratum barely moves. The NMR median moves materially, so the rank association
between block count and correlation was tested directly: Spearman **+0.078 (p = 0.82)** for
X-ray and **+0.227 (p = 0.21)** for NMR — weak and not significant in either. The NMR shift is a
small-sample consequence of *which* 17 survive rather than block count tracking the effect. It is
reported as such, and the all-domains fit using the individual-double bootstrap for the
degenerate domains is carried as a declared sensitivity.

Checked operationally: **all 8 kept X-ray and all 17 kept NMR domains have strictly positive CI
width** (X-ray 0.395–0.800, NMR 0.237–0.972), so `meta_analyze` will accept every one of them.
Step 2.5 can now be fed.

## 5. Within-position-pair results, for step 2.2's test

| stratum | all domains | at ≥3 blocks |
|---|--:|--:|
| X-ray | 40/48 (83%) | 36/44 (82%) |
| NMR | 85/103 (83%) | 63/78 (81%) |

**83% in both strata independently**, and the fraction is unchanged by the A3 screen. The
clustered sign test in step 2.5 clusters these by domain, so the relevant count for the attainable
p-floor is the number of *domains*, not the 151 pairs: 2/2⁸ = 0.0078 for X-ray at k = 8 and
2/2¹⁷ ≈ 1.5 × 10⁻⁵ for NMR at k = 17. Both are inside the attainable range, which Row B's k = 3
(floor 0.25) was not.

## 6. Runtime — the log timings are sleep-contaminated and must not be quoted

The host slept repeatedly during this run. The harness records **wall-clock** per draw, so the
suspension was charged to whichever draw was in flight:

```
[6ACV] draw 4/5 (seed 40): 411 sequences in 15348.0 s
[6ACV] draw 5/5 (seed 41): 411 sequences in 19644.1 s
```

A 411-sequence pass at K = 8 takes about two minutes. Summing `runtime_seconds` across the 32
artifacts gives **33.54 h**, against a compute floor of **6.90 h** from taking each domain's
*fastest* draw × 5 — an inflation factor of **4.9×**.

**The per-draw figures in these artifacts are therefore unusable as throughput data**, unlike the
X-ray stratum where the 5× spread was genuine host contention worth recording. Throughput from
the fastest draw per domain: **0.029 s/seq/order median** (min 0.016, max 0.504), matching
Study 1's model and the X-ray stratum's clean cluster.

Scores, ICCs and correlations are wall-clock-independent, so nothing in sections 1–5 is affected.
The process was also reported by the job harness as exiting `-1`; that is the harness losing a
detached shell across the sleep, not a failure — there is no traceback, all 32 artifacts exist,
and the stratum index is only written after the last domain.

**Lesson for any future long run on this host:** `caffeinate -s -w <pid>` while it runs, and
treat `runtime_seconds` as suspect unless the machine is known to have stayed awake. Recording
process CPU time alongside wall clock would make this self-diagnosing; not done here.

## 7. Limitations

- **No legacy comparison exists for any NMR domain.** `legacy_comparability` is `null` for all
  32 — Row B published nothing in this stratum, so the K = 32 versus K = 8 check that caught
  `4G3O` in the X-ray run (§3 of the step-2.4 write-up) has no counterpart here. These numbers
  are unreplicated.
- **Model 0 is still arbitrary.** §2 shows the choice is not catastrophic; it does not show it is
  right. Scoring several models per ensemble and treating model as a second variance component
  would answer it, and is deferred.
- **The A3 threshold was chosen after seeing the correlations.** Disclosed in A3 and §4, with
  the measured effect on both medians and the weak rank association. The all-domains sensitivity
  is the guard, not a substitute for having chosen blind.
- **The 15 excluded NMR domains include the three highest correlations in the stratum**
  (`2KRU` +0.723, `1K1V` +0.709, `2WQG` +0.689, all 2 blocks). The screen is on block count, not
  on ρ, but it is worth stating that the exclusions are not concentrated at the bottom.
- **Still no cross-domain aggregation.** No τ², no prediction interval, no sign test. Everything
  above is per-domain or descriptive; step 2.5 is the inferential step.
- **Nothing is committed yet.**

## 8. Artifacts

- 32× `benchmarks/score_only_epistasis_study2_{code}_n300_k8_d5_s37-41_v2.json`
- `benchmarks/score_only_epistasis_study2_nmr_index_n300_k8_d5_s37-41_v2.json` — per-domain
  `meta_inputs` for step 2.5; the index itself performs no pooling, by design
- `research_plan/rowC-reliability-generalization.md` — amendment **A3**

43 per-domain artifacts now exist across both strata (11 X-ray + 32 NMR).

## Next

Step 2.5 — aggregation, both strata separately, X-ray as the headline:
`meta_analyze` over the per-domain Fisher-z correlations with standard errors from
`z_se_from_ci` on the block-bootstrap intervals, at k = 8 (X-ray) and k = 17 (NMR); the
Higgins–Thompson–Spiegelhalter prediction interval as the primary estimand; and
`clustered_sign_test` on the within-pair correlations clustered by domain. The all-domains fit
with individual-double standard errors runs as the declared sensitivity, and the excluded
domains are reported descriptively.

Two mechanical consequences of the k values, worth knowing before the numbers land.
`meta_analyze` refuses k < 3 and flags `small_k_caveat` below k = 5, so **neither stratum trips
either guard** at k = 8 and k = 17 — but τ² is poorly determined far above k = 5, and the
Higgins–Thompson–Spiegelhalter prediction interval carries t on k−2 df, which is 6 df for X-ray.
The interval will be wide, and that width is the answer rather than a defect in it.
In `clustered_sign_test`, `_EXACT_MAX_CLUSTERS = 16`, so the X-ray stratum at k = 8 gets
**exact enumeration** of all 2⁸ sign assignments while NMR at k = 17 falls to sampled
permutation — the two strata's p-values come from different null constructions and should be
labelled accordingly.
