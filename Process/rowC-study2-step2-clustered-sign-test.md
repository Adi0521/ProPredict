# Row C Study 2, step 2.2 — the domain-clustered sign test

**Date:** 2026-11-28
**Companions:** `research_plan/rowC-reliability-generalization.md` (Study 2),
`Process/rowC-study2-step1-meta-analysis.md` (step 2.1),
`Process/rowB-step2-stability-arm.md` (the result this supersedes).

## What this was

Row B's within-position-pair claim: at a fixed pair of positions, does the model's non-additivity
track experimental epistasis across substitution identities? Pooled over three domains it
reported **20 of 24 position pairs positive, sign test p = 0.002**.

Position pairs inside a domain share constituent single mutations, the backbone and the assay
batch, so 24 pairs are not 24 independent units. The pre-registration already marked that
p-value anti-conservative and superseded. This step built the replacement.

**Delivered.** `epistasis_stats.clustered_sign_test` and `min_attainable_p`, 18 tests (83 in the
file now, all passing without weights, GPU or the parquet).

## 1. The finding that changes what this step is

The only exchangeable unit under clustering is a **whole domain** — flip the sign of all of a
domain's pairs together. With k domains there are 2^k sign assignments, so a clustered p-value is
quantised in units of 2^−k and the smallest two-sided value attainable is **2/2^k**:

| domains | smallest attainable clustered p |
|--:|--:|
| 3 | **0.25** |
| 6 | 0.031 |
| 11 | 0.00098 |
| 32 | 4.7e-10 |

**At three domains the floor is 0.25.** Had every position pair in all three domains been
positive — a far stronger result than was observed — the clustered p-value still could not have
gone below 0.25. Row B's p = 0.002 was therefore not a number needing widening; it was outside
the attainable range of any correctly clustered test on that design.

This is the same structural failure as step 2.1's: τ² inestimable at k = 3, and now no
cluster-level test resolvable at k = 3. Three clusters is not a sample. The two failures are
independent discoveries of one fact about Row B, and neither is a defect in its arithmetic — the
arithmetic was right for a question the design could not answer.

So step 2.2 is less a correction than the **first time the question is askable**: at the 11 X-ray
domains from step 2.0 the floor is 0.00098, and at 32 NMR domains it is effectively absent.

`min_attainable_p` is returned on every call, so a clustered p-value cannot be read without the
floor that bounds it, and two further fields fire automatically: `no_significance_attainable` when
the floor exceeds 0.05 (k ≤ 5), and `at_resolution_floor` when the returned p-value *is* the
floor, meaning the true value may be smaller but this design cannot resolve it.

## 2. What the function computes

| | choice | why |
|---|---|---|
| Primary test | cluster-level sign flipping, **exact** by enumeration while 2^k ≤ 65536 | distribution-free and exact at a k where asymptotics are precisely what is unavailable |
| Statistic | mean over domains of each domain's mean | equal weight per domain |
| Interval | cluster bootstrap (whole domains resampled) on the fraction positive and the median | a p-value above a floor says nothing about size |
| Overstatement | naive unit-level sign test and Wilcoxon reported beside it | measures the old design's error instead of arguing about it |
| Dependence | `design_effect` and `effective_n_units` | makes "24 pairs are worth how many?" a number |

Above 16 clusters the test samples assignments under a recorded seed, always including the
observed one so the p-value can never come back as zero. The NMR stratum (32 domains) takes that
path; the X-ray stratum (11) is exact.

**Equal weight per domain is the load-bearing choice**, and it is not cosmetic. Qualifying pairs
run 7–18 per domain, so per-pair pooling lets one domain carry three times another's weight on a
question about domains. The test
`test_cluster_weighting_differs_from_unit_pooling_when_sizes_differ` constructs the case where
the two disagree in *sign*: one 30-pair domain at −0.3 against three 3-pair domains at +0.4/+0.5/
+0.45 gives a unit-pooled mean of −0.127 and a cluster-weighted mean of +0.263. The
unit-pooled statistic is returned as `unit_weighted_mean` so the difference is always visible
rather than assumed negligible.

`design_effect` is the cluster-bootstrap variance of the unit-weighted mean over the variance an
independence assumption would give. On an 11-domain synthetic panel with within-domain structure
it came out **7.4**, i.e. 110 position pairs carrying the information of about 15 independent
ones. That ratio is the clearest single statement of what the old pooled test got wrong.

## 3. Reported, not silently handled

- Correlations of exactly zero have no sign: excluded from the sign counts, retained in the
  means where they are informative, and the count reported as
  `n_zero_excluded_from_signs`.
- Single-pair domains are kept and listed in `single_unit_clusters` rather than dropped.
- Fewer than three clusters is refused outright, with the floor in the reason.
- Non-finite values are refused rather than dropped, so a caller decides deliberately.

## 4. Limitations

- **Sign flipping tests symmetry about zero**, which is slightly stronger than "the median is
  zero". For the plausible alternative here — a real positive association — this does not matter,
  but it is not literally a test of the median.
- **Equal domain weighting answers a different question** from unit pooling, and neither is
  universally right: equal weighting treats the next *domain* as the unit of generalization,
  which is what Study 2 is about, but it discards the fact that some domains are measured on more
  pairs. Both are reported.
- **The design effect is estimated from the same clusters** it describes, so at k = 11 it is
  itself imprecise.
- **A cluster bootstrap at k = 11 resamples 11 units.** Its interval is honest but coarse; at
  k = 3 it would be near-useless, which is one more way the old design was underpowered.
- **No reference-implementation cross-check**, same caveat as step 2.1. The exact enumeration is
  verified against hand arithmetic at k = 3 (p = 2/8) and the naive path against
  `scipy.stats.binomtest`.

## 5. Tests

18 new: the floor formula at k = 3/6/11 and one-sided; k = 3 unable to clear 0.05 even with every
unit strongly positive, while the naive test on the same data reports p < 1e-5; exact enumeration
against hand arithmetic; all-domains-positive at k = 11 landing exactly on 2/2048 with
`at_resolution_floor` set; the naive path reproducing Row B's published 20/24 (p ≈ 0.00152,
reported as 0.002 — pinning the number being superseded); cluster versus unit weighting
disagreeing in sign; design effect above 1.5 under within-cluster correlation and near 1 without
it; a symmetric null not producing a small p; invariance under positive rescaling; one-sided
alternatives halving the floor; the sampled path reproducible under seed and never returning
zero; zero exclusion; single-unit-cluster flagging; bracketing of the median by its bootstrap
interval; k < 3 refusal; non-finite and length-mismatch refusals; unknown alternative refused.

One test was wrong on first write and is worth recording: I asserted a unit-pooled mean would be
negative on data where it is +0.027. The arithmetic, not the implementation, was wrong — the
negative domain was not large enough to dominate. Fixed by pinning both means to their exact
hand-computed values rather than to inequalities, which is what the test should have done in the
first place.

## Next

Step 2.3 — `benchmark_score_only_epistasis.py`: multi-draw support (`--draws`, `--seeds`),
removal of the three-domain quota and the first-come selection it implies, stratum tagging,
per-domain ICC via `icc_reliability`, and artifact stamps carrying D and the seed list. This is
the first step of Study 2 that touches the scoring harness rather than pure statistics.

Then 2.4 (run the 11 X-ray domains, ~2 h, then the 32-domain NMR stratum) and 2.5 (analysis and
write-up, using `meta_analyze` and `clustered_sign_test`).
