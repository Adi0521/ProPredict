# Row C Study 2, step 2.1 — `meta_analyze`: the prediction interval

**Date:** 2026-11-28
**Companions:** `research_plan/rowC-reliability-generalization.md` (Study 2),
`Process/rowC-study2-step0-domain-eligibility.md` (step 2.0, the 11 + 32 domains),
`Process/rowB-score-only-epistasis.md` (the three-domain result this supersedes).

## What this was

Row B reported a pooled Spearman correlation of +0.208 [+0.034, +0.372] over three domains.
That interval is a statement about **those three domains**, not about the next protein, and with
k = 3 the between-domain variance was not estimable at all — so no statement about the next
protein was available even in principle.

Study 2's primary estimand is therefore a **prediction interval**: where a new domain's
correlation would plausibly fall. This step built the estimator. Pure statistics, no scoring, no
data dependency.

**Delivered.** `epistasis_stats.meta_analyze` plus `z_se_from_ci` / `z_se_from_n`, 25 tests
(65 in the file now, all passing without weights, GPU or the parquet).

## 1. What it computes

| quantity | choice | why |
|---|---|---|
| Scale | Fisher z, `arctanh(rho)` | a correlation's variance depends on where it sits; z stabilises it |
| τ² (between-domain variance) | **REML**, DerSimonian–Laird reported beside it | DL underestimates τ² and is anti-conservative at small k, and k = 11 is small |
| τ² interval | Q-profile | inverts the heterogeneity statistic; no normality assumption on τ̂² |
| Mean's CI | **Hartung–Knapp–Sidik–Jonkman**, t on k−1 df | accounts for τ² being estimated from the same 11 studies |
| Prediction interval | Higgins–Thompson–Spiegelhalter, `μ ± t(k−2)·sqrt(τ² + se_μ²)` | carries both between-domain spread and uncertainty in the mean |
| I² | `max(0, (Q − (k−1))/Q)` | conventional; itself imprecise at this k |
| Verdict | `generalizable` = CI excludes 0 **and** PI lower bound > 0 | the pre-registered rule, applied by code rather than by eye |

`k < 3` is refused outright with the reason naming Row B's limitation. `k < 5` returns a
`small_k_caveat` — τ² is estimable but badly determined and the t multiplier on 1 df is 12.7, so
the interval is honest and nearly uninformative.

The prediction interval's multiplier is a **Student t quantile on k−2 degrees of freedom**, not a
normal quantile: 2.26 against 1.96 at k = 11, about 15% wider. Substituting the normal quantile
is the quiet way to manufacture a positive lower bound on the one interval that decides the
study's headline, so it is pinned by a test against scipy rather than left to review.

## 2. The correction: I had the standard-error mechanism backwards

The step was proposed with this argument for taking each domain's standard error from its
residue-pair block bootstrap rather than the textbook `1.06/sqrt(n−3)`:

> too-small standard errors inflate each domain's weight, which shrinks the estimated
> between-domain variability, which shrinks both the confidence interval and the prediction
> interval. All the errors point the same way — toward overstating how well the association
> generalizes.

**That is wrong, and the test written to assert it failed.** Measured on an 11-domain panel,
formula se = 0.0615 against a plausible bootstrap se = 0.1538:

| | τ² | I² | mean's CI (ρ) | prediction interval (ρ) | verdict |
|---|--:|--:|---|---|---|
| formula se (understated) | 0.0176 | 82% | +0.109, +0.296 | **−0.108, +0.481** (w 0.589) | not generalizable |
| block-bootstrap se | 0.0000 | 0% | +0.109, +0.296 | **+0.102, +0.302** (w 0.200) | generalizable |

The actual mechanism: the scatter among the domains' estimates is **fixed by the data**, and the
model splits it into real between-domain differences and within-domain imprecision,
`τ² ≈ observed scatter − within-domain variance`. Understate the second and the leftover is
pushed into the first. So τ² and I² go **up**, not down; the pooled mean's interval is unchanged
to three decimal places because τ² absorbs the slack and `se_μ` barely moves (0.0441 vs 0.0464);
and the prediction interval gets **wider**, not narrower.

Three consequences worth carrying forward.

1. **The real damage is misattribution, not a direction of bias.** Decoding and sampling noise
   gets booked as genuine protein-to-protein heterogeneity. That corrupts τ² and I² directly,
   and with them the secondary question of whether backbone provenance (X-ray vs NMR) changes
   the association — a question whose entire content is a between-stratum heterogeneity
   comparison.
2. **My "conservative choice" framing for block-bootstrap standard errors does not survive.** In
   this example the honest wider standard errors make the headline claim *easier*, not harder.
   The case for them is that they are the **correct split**, full stop. Any argument that reaches
   for them because they are safer is arguing for the wrong reason and would have to be
   abandoned the moment the arithmetic went the other way.
3. The choice remains load-bearing, just for different quantities than advertised: τ², I², the
   prediction interval and the stratum comparison, rather than the pooled mean.

Both the measured table and the corrected mechanism are now in `z_se_from_n`'s docstring — i.e.
attached to the function someone would reach for by mistake — and pinned by
`test_understated_ses_misattribute_noise_as_between_domain_heterogeneity`, which asserts the
quantities that actually move and says in its own docstring that a guess about the direction is
not reliable.

## 3. One thing deliberately not asserted

The prediction interval is **always** at least as wide as the normal-quantile confidence interval
(it adds τ² to the variance and uses a larger multiplier), and that is tested over 200 random
configurations plus the containment of both endpoints.

It is **not** always wider than the Hartung–Knapp interval. Over a randomised sweep of 3000
configurations it came out narrower in 4, all at small k with moderate heterogeneity. The
tempting test — "PI contains CI" — would therefore have been a false assertion that passes
almost always, which is worse than no test. Only the guaranteed relation is asserted, and the
exception is recorded in the docstring with its measured rate.

## 4. Why Hartung–Knapp is reported with two sensitivities rather than alone

Plain Hartung–Knapp, with no truncation variant, can come out **narrower** than the normal
interval when the domains are very homogeneous — a known property, not a defect here. Rather
than pick a variant after seeing the data, all three intervals for the mean are returned on every
call: `ci95` (Hartung–Knapp, primary), `ci95_normal` (same τ², normal quantile) and `ci95_dl`
(DerSimonian–Laird τ²). Likewise `tau2_reml` and `tau2_dl` are both present whichever is
primary. Nothing can be chosen after the fact because everything is always there.

## 5. Limitations

- **Not a Spearman-specific transformation.** Fisher z is derived for Pearson correlations;
  applied to Spearman it is an approximation. Taking the standard error from the block bootstrap
  rather than a closed-form Spearman variance sidesteps most of the concern, but not the
  transformation itself.
- **`tanh(μ)` is a median, not a mean.** The back-transform is monotone, so interval endpoints
  map correctly, but the pooled point estimate must not be described as an average correlation.
  The return value carries this as `rho_mean_kind`.
- **Random effects assume exchangeable domains.** Eleven Tsuboyama domains of 47–72 residues are
  exchangeable only within that corpus; the prediction interval predicts a new domain *like
  these*, which is not the same as a new protein.
- **τ² at k = 11 is imprecise**, which is why its Q-profile interval is reported rather than the
  point estimate alone. I² inherits that imprecision.
- **Nothing here is validated against a reference implementation.** The DerSimonian–Laird path is
  checked against hand arithmetic on a three-study example (Q = 18, τ² = 0.08, I² = 8/9 exactly);
  REML is checked by recovering a known τ² at k = 400. Neither is a cross-check against `metafor`
  or `statsmodels`, and a disagreement with one would be worth knowing about.

## 6. Tests

25 new, in `tests/test_epistasis_stats.py`: hand-computed DerSimonian–Laird closed form; the
homogeneous equal-standard-error case reducing to the plain mean; τ² = 0 still receiving a t-based
prediction interval; recovery of a known mean and τ² at k = 400; PI ⊇ normal CI over 200 random
configurations; the t(k−2) multiplier pinned against scipy; location invariance (shift every
effect → mean shifts, τ²/I²/Q/PI-width do not); I² bounded; τ² interval bracketing its point
estimate; Fisher z round-trip and strict (−1, 1) bounds; weights summing to one with the precise
domain weighted higher; labels carried through; the decision rule needing both conditions;
k = 3 allowed but caveated; k < 3 refused; ρ = ±1 refused rather than nudged; missing standard
errors naming the right helper; non-positive, non-finite and mismatched inputs refused; unknown
method and transform refused; both τ² estimators present under either primary; `z_se_from_ci`
round-trip and its rejections; `z_se_from_n` refusing tiny n; and the misattribution test above.

## Next

Step 2.2 — the **domain-clustered sign test** for the within-position-pair ranking claim. Row B's
pooled result (20 of 24 position pairs positive, p = 0.002) treated 24 pairs as independent when
pairs inside a domain share single mutations, so that p-value is anti-conservative and the
pre-registration already marks it superseded. Pure statistics again, no scoring.

Then 2.3 (multi-draw support and quota removal in `benchmark_score_only_epistasis.py`), 2.4 (run
the 11 X-ray domains, then the NMR stratum), 2.5 (analysis and write-up).
