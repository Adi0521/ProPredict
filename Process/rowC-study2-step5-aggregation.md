# Row C Study 2, step 2.5 — cross-domain aggregation

**Date:** 2026-12-01
**Companions:** `research_plan/rowC-reliability-generalization.md` (Study 2, amendment A3),
`Process/rowC-study2-step4-xray-run.md` (primary stratum run),
`Process/rowC-study2-step4b-nmr-run.md` (secondary stratum run),
`Process/rowC-study2-step1-meta-analysis.md` and `-step2-clustered-sign-test.md` (the estimators).
**Artifact:** `benchmarks/study2_aggregation_n300_k8_d5_s37-41.json`
**Code:** `benchmarks/analyze_study2_aggregation.py`, `tests/test_study2_aggregation.py` (20 tests)

## What this was

The inferential step, and the only one that answers Study 2's actual question. Everything
before it was per-domain. Two estimators, each stratum separately, never pooled:

* `meta_analyze` over per-domain Spearman correlations on the Fisher-z scale, standard errors
  from each domain's residue-pair **block-bootstrap** interval via `z_se_from_ci`. The primary
  estimand is the **Higgins–Thompson–Spiegelhalter prediction interval** — the range for a
  **new** protein — not the pooled confidence interval.
* `clustered_sign_test` over per-position-pair correlations with the **domain** as cluster.

Amendment A3's screen applies to the meta-analysis only. It exists to remove degenerate
*standard errors*; the sign test consumes none, so it runs on every domain in the stratum. That
scope distinction is asserted by a test rather than left to the reader.

## 1. The answer

**The association does not generalize to the next protein in the primary stratum.**

| | X-ray (**primary**, k=8) | solution NMR (secondary, k=16) |
|---|--:|--:|
| pooled ρ | **+0.298** | +0.474 |
| CI95 of the mean (Hartung–Knapp) | **[+0.037, +0.521]** | [+0.348, +0.582] |
| **PI95 for a new domain (HTS)** | **[−0.396, +0.775]** | [+0.075, +0.742] |
| τ² (between-domain variance) | 0.0748 | 0.0377 |
| τ² 95% (Q-profile) | [0.0164, 0.4047] | [0.0098, 0.1899] |
| I² | 73.1% | 59.0% |
| Q test | p = 0.0005 | p = 0.0015 |
| CI excludes zero | yes | yes |
| **PI lower bound above zero** | **no** | yes |
| **verdict** | **not generalizable** | generalizable, *but see §3* |

The X-ray stratum has a **positive mean whose confidence interval excludes zero, and a
prediction interval that spans zero.** Under the pre-registered decision rule — both conditions
required — the verdict is negative. In words: the association holds on average over the eight
domains measured, and cannot be relied on for the next protein.

This is precisely the distinction Row B was structurally unable to draw. Row B reported a pooled
interval over three domains; at k = 3 τ² is not estimable at all, so no prediction interval
existed even in principle. Here τ² = 0.075 with a Q-profile interval excluding zero and
I² = 73%, meaning **most of the spread between domains is real protein-to-protein difference,
not sampling noise.** A single number does not describe the next protein.

## 2. The X-ray verdict is robust; every sensitivity agrees

Each row changes exactly one choice from the primary.

| X-ray | k | ρ | CI95 | PI95 | τ² | I² | verdict |
|---|--:|--:|---|---|--:|--:|---|
| **primary** (block-bootstrap SE, REML) | 8 | +0.298 | [+0.037, +0.521] | **[−0.396, +0.775]** | 0.075 | 73% | no |
| DerSimonian–Laird instead of REML | 8 | +0.298 | [+0.037, +0.521] | [−0.397, +0.775] | 0.075 | 73% | no |
| mean-of-5-draws as the effect | 8 | +0.317 | [+0.056, +0.537] | [−0.374, +0.782] | 0.074 | 72% | no |
| all 11 domains, individual-double SE | 11 | +0.292 | [+0.117, +0.450] | [−0.317, +0.731] | 0.071 | 95% | no |
| all 11 domains, textbook `1.06/√(n−3)` SE | 11 | +0.293 | [+0.118, +0.450] | [−0.317, +0.732] | 0.071 | 95% | no |

The prediction interval spans zero in all five. The verdict does not depend on the τ² estimator,
on whether the effect is one draw or the five-draw mean, on the A3 screen, or on the
standard-error source. **τ² moves only 0.075 → 0.071 when the three screened domains are added
back**, so the X-ray conclusion is not an artifact of amendment A3 — which matters, because A3
was chosen after the correlations were visible.

## 3. The NMR "generalizable" verdict does **not** survive its own sensitivity

This is the finding that changes how §1's right-hand column should be read.

| solution NMR | k | ρ | PI95 | τ² | I² | verdict |
|---|--:|--:|---|--:|--:|---|
| **primary** (block-bootstrap SE) | 16 | +0.474 | **[+0.075, +0.742]** | 0.038 | 59% | yes |
| DL instead of REML | 16 | +0.474 | [+0.099, +0.731] | 0.034 | 59% | yes |
| mean-of-5-draws effect | 16 | +0.479 | [+0.071, +0.749] | 0.040 | 60% | yes |
| **all 32 domains, individual-double SE** | 32 | +0.428 | **[−0.183, +0.801]** | **0.096** | 96% | **no** |
| all 32 domains, textbook SE | 32 | +0.429 | [−0.184, +0.801] | 0.096 | 96% | no |

Adding the 16 screened-out domains back **more than doubles τ² (0.038 → 0.096)** and flips the
verdict. The positive NMR result holds only on the A3-screened subset, and its lower bound was
never comfortable: +0.075 is a hair above zero on a stratum that is secondary by
pre-registration.

**The all-domains row is not a clean arbiter either, and must not be read as one.** It uses
individual-double standard errors, which assume doubles are independent; they are not. The
`z_se_from_n` docstring records the measured consequence — understated within-domain error is
rebooked as between-domain heterogeneity, inflating τ² and I². I² = 96% here against 59% in the
primary is that mechanism, not a discovery. So the sensitivity is biased *against* the
generalization claim by construction.

The honest reading, then: **X-ray is a robust no; solution NMR is indeterminate** — positive on
the subset where its standard errors are trustworthy, negative on the full set where they are
not, with no version of the analysis that is both complete and correctly weighted. It is not
evidence of generalization and it does not override the primary stratum.

## 4. The sign test: direction generalizes even though magnitude does not

| | X-ray | solution NMR |
|---|--:|--:|
| clusters (domains) | 11 | 32 |
| units (position pairs) | 48 | 103 |
| pairs positive | 40/48 (83%) | 85/103 (83%) |
| cluster means positive | **11/11** | 31/32 (only `1PSE`) |
| cluster-weighted mean ρ | +0.256 | +0.287 |
| **clustered p (sign-flip)** | **0.00098** | 0.00005 |
| attainable p-floor, 2/2^k | **0.00098** | 4.7 × 10⁻¹⁰ |
| null construction | **exact**, all 2¹¹ assignments | sampled, 20 000 permutations |
| naive unclustered sign-test p | 3.3 × 10⁻⁶ | 1.4 × 10⁻¹¹ |
| design effect | 1.58 (≈30 effective units of 48) | 0.96 (none) |
| cluster-bootstrap CI, fraction positive | [0.70, 0.95] | [0.75, 0.90] |

**The X-ray p-value sits exactly on its own floor.** All eleven domain means are positive, so the
observed statistic is the most extreme of the 2048 possible sign assignments and the test is
*saturated*: it cannot distinguish this from arbitrarily stronger evidence. That is a ceiling on
what k = 11 can show, not a weak result — and it is the first time the question has been askable,
since Row B's k = 3 had a floor of 0.25 against a published p of 0.002, a value outside the
attainable range of any correctly clustered test.

The design effect of 1.58 means the 48 pairs carry about 30 independent units' worth of
information — the naive p of 3.3 × 10⁻⁶ overstates the evidence by orders of magnitude, as
expected, but the clustered test still clears its floor.

Two domains show the two estimands coming apart at the individual level, not just in
aggregate. **`1ORC`'s domain-level correlation is −0.070 — the only negative in the X-ray
stratum — yet its within-pair cluster mean is +0.168**, comfortably positive. And **`3DKM`,
at +0.376 the third-strongest domain overall, has the *lowest* cluster mean of all eleven
(+0.027).** Pooling 300 doubles across a domain's position pairs is a different measurement from
averaging the correlations computed within each pair, and the ranking is not preserved. Neither
is wrong; they are answers to different questions, which is the point of §4 below.

### Why §1 and §4 are not in conflict

They answer different questions, and the pair of answers *is* the result:

* The **sign test** asks whether the within-position-pair association is positive, treating each
  domain as one observation. **It is, in both strata, as strongly as the design allows.**
* The **meta-analysis** asks what *magnitude* to expect on a new protein, carrying the genuine
  spread between domains. **That spread is too large for any single value**, τ² = 0.075,
  I² = 73%, prediction interval −0.40 to +0.78.

So: **the direction of the model-vs-experiment epistasis association generalizes; its magnitude
does not.** ProteinMPNN's four-term epistasis signal points the right way on a new domain far
more often than chance, and the correlation it will achieve there is unpredictable from these
domains — plausibly anywhere from mildly negative to strong. Any downstream use that needs a
calibrated effect size per protein is unsupported; a use that needs only a direction is supported.

## 5. Per-domain weights, and what carries the X-ray result

| domain | ρ | se(z) | weight |
|---|--:|--:|--:|
| `1YU5` | +0.687 | 0.177 | 0.123 |
| `1TG0` | +0.591 | 0.165 | 0.128 |
| `3DKM` | +0.376 | 0.166 | 0.128 |
| `3L1X` | +0.272 | 0.199 | 0.115 |
| `1TUD` | +0.258 | 0.159 | 0.131 |
| `4G3O` | +0.044 | 0.113 | 0.150 |
| `1LP1` | +0.007 | 0.227 | 0.104 |
| `1ORC` | −0.070 | 0.182 | 0.121 |

Weights run 0.104–0.150 — nearly uniform, because τ² dominates the denominator once it is this
large. No single domain drives the estimate, and the heterogeneity is not one outlier: the
range runs smoothly from −0.07 to +0.69. `4G3O` carries the *largest* weight while sitting near
zero, which is worth noting against §3 of the step-2.4 write-up — `4G3O` is the domain whose
association was still climbing in K, measured at +0.103 at K = 32 and +0.044 here at K = 8.

## 6. Limitations

- **k = 8 and k = 16 are small for τ².** Neither trips `meta_analyze`'s guards (refuses k < 3,
  flags below k = 5), but the X-ray τ² interval is [0.016, 0.405] — a 25-fold range. The
  prediction interval's width is itself imprecisely known, and its t multiplier is 2.447 on
  6 df. A wider PI from more domains would not be a surprise.
- **A3 was chosen after the correlations were visible.** §2 shows the X-ray verdict is
  insensitive to it, which is the strongest available defence but not the same as having chosen
  blind.
- **No version of the NMR analysis is both complete and correctly weighted** (§3). Fixing this
  needs more position-pair blocks per domain — more doubles sampled per domain, not more
  domains — and is deferred.
- **Everything is at K = 8 and D = 5, draw 1 primary.** Row B's published figures are at K = 32
  and are not comparable (step-2.4 write-up §3). The strata are not comparable to each other
  either: different proteins, not the same proteins solved two ways.
- **One stratum, one assay source.** All 43 domains are Tsuboyama 2023. Generalization across
  *assays* is untouched, and the prediction interval is for a new domain from this corpus, not a
  new experiment.
- **`eps_exp` assumes DMS(WT) = 0** throughout, as recorded in each artifact's
  `experimental_semantics`.

## 7. Verification

20 new tests in `tests/test_study2_aggregation.py`, pure, no artifacts read: both A3 clauses
(block count, boundary and inverted intervals, reasons accumulating rather than first-wins, and
a test that the screen is blind to ρ by giving it mirrored effects with identical geometry); the
three standard-error sources each reaching `meta_analyze` with distinct values, the block-bootstrap
SE provably wider than the individual-double one, a zero-width interval refused with the domain
named; the sign test keeping screened-out domains and clustering by domain not pair; and
stratum assembly — k < 3 reported invalid rather than raising, the primary flag following the
pre-registration, excluded domains retained with ρ and reasons, and no cross-stratum pooling key.

`ruff check .` and `ruff format --check .` clean.

## Next

Study 2 is answered. What remains is reporting rather than analysis:

1. **Commit** — steps 2.0–2.4b are committed through `c70cf0f`. Still uncommitted: this
   write-up, `benchmarks/analyze_study2_aggregation.py`, its tests, the aggregation artifact,
   and amendment A3 in the pre-registration.
2. **Row B's claim needs amending** in whatever document carries it. Its pooled interval over
   three domains cannot support a generalization claim, and its 20/24 sign test p = 0.002 was
   below the attainable floor of a correctly clustered test at k = 3. The direction survives;
   the magnitude and the p-value do not.
3. The deferred follow-ups above: more doubles per domain to fix the block degeneracy, several
   NMR ensemble models as a second variance component, and a second assay source.
