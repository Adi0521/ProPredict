# Row C Study 2, step 2.4 — the X-ray stratum run

**Date:** 2026-11-28
**Companions:** `research_plan/rowC-reliability-generalization.md` (Study 2),
`Process/rowC-study2-step0-domain-eligibility.md` (the 11 domains),
`Process/rowC-study2-step3-harness.md` (the harness),
`Process/rowB-step2-stability-arm.md` (the three published domains).

## What this was

The primary stratum scored: **11 X-ray domains, 300 doubles each, K = 8, D = 5 decoding draws**
(seeds 37–41), protocol `score_only/v2`, ProteinMPNN `v_48_020`. 11/11 completed, exit 0.

No cross-domain pooling here — that is step 2.5. This write-up reports per-domain results, the
two findings that constrain what 2.5 can do, and one claim of mine from step 2.3 that the run
falsified.

## 1. Per-domain results

| PDB | pairs | position pairs | ρ (draw 1) | block 95% CI | ICC(1,1) | ICC(1,5) | draw range of ρ | ρ (mean of 5) |
|---|--:|--:|--:|---|--:|--:|--:|--:|
| 1YU5 | 300 | 4 | +0.687 | [+0.419, +0.814] | 0.982 | 0.996 | 0.039 | +0.708 |
| 1TG0 | 300 | 3 | +0.591 | [+0.150, +0.662] | 0.931 | 0.985 | 0.118 | +0.590 |
| 3DKM | 300 | 16 | +0.376 | [+0.055, +0.608] | 0.967 | 0.993 | 0.076 | +0.382 |
| 5JRT | 300 | **1** | +0.335 | [+0.335, +0.335] | 0.955 | 0.991 | 0.020 | +0.328 |
| 1I2T | 300 | **1** | +0.304 | [+0.304, +0.304] | 0.964 | 0.993 | 0.101 | +0.282 |
| 3L1X | 300 | 9 | +0.272 | [−0.138, +0.565] | 0.972 | 0.994 | 0.053 | +0.291 |
| 1TUD | 300 | 8 | +0.258 | [−0.049, +0.519] | 0.967 | 0.993 | 0.093 | +0.286 |
| 1F0M | 300 | 2 | +0.214 | [+0.055, +0.352] | 0.904 | 0.979 | 0.105 | +0.275 |
| 4G3O | 300 | 7 | +0.044 | [−0.159, +0.273] | 0.979 | 0.996 | 0.090 | +0.111 |
| 1LP1 | 300 | 3 | +0.007 | [−0.216, +0.584] | 0.947 | 0.989 | **0.154** | **−0.057** |
| 1ORC | 300 | 3 | −0.070 | [−0.313, +0.370] | 0.973 | 0.994 | 0.087 | −0.025 |

Median ρ (draw 1) **+0.272**. Reliability is high everywhere: **ICC(1,1) ranges 0.904–0.982**,
all valid, and ICC(1,5) 0.979–0.996.

Worth noting on its own: this is the **four-term epistasis contrast**, which the K-sweep measured
as roughly 4× noisier than the single-mutant quantity and argued needed K≈32 for comparable
reliability. At K = 8 over 300 doubles it still reaches ICC(1,1) ≥ 0.90 on all eleven domains.

## 2. Finding 1 — high reliability does not make the association stable

The per-draw spread is the thing D = 5 was bought for, and it is large relative to the effect:

| | |
|---|--:|
| median range of ρ across the 5 draws | **0.090** |
| maximum range (1LP1) | **0.154** |
| median ρ itself | +0.272 |

So a published per-domain correlation can move by ~0.1 — a third of the median effect — purely
on which decoding orders were drawn, **while ICC(1,1) sits at 0.90–0.98**. Reliability of the
per-pair quantity and stability of a correlation computed from it are different things, and the
first does not bound the second in any way a reader would guess.

**1LP1 changes sign**: ρ = +0.007 on draw 1, −0.057 averaged over five. Its draw range is 0.154
and its block interval spans [−0.216, +0.584]. Any single-draw reading of that domain is
arbitrary in sign.

This is the direct justification for the whole D ≥ 3 amendment, now measured on association
rather than inferred from reliability — and it is a warning about every single-draw per-domain ρ
in Row B.

## 3. Finding 2 — the published numbers are at K = 32, so draw 1 is NOT comparable to them

Step 2.3 asserted that draw 1 at seed 37 "keeps the number on the same scale as Row B's
published figures". **That was wrong, and the verification caught it** — which is exactly why the
check measures rather than assumes.

The committed stability artifacts are `..._n300_k32_v2.json`: Row B's published association used
**K = 32**. Study 2 uses the Study-1-ratified **K = 8**. Same seed, same 300 pairs, same protocol
and checkpoint — but a different number of decoding orders, so a different batch:

| domain | shared pairs | same seed | max abs Δ eps_model | differing config | comparable |
|---|--:|---|--:|---|---|
| 4G3O | 300 | yes | 0.0160 | `decoding_orders` | **no** |
| 3DKM | 300 | yes | 0.0083 | `decoding_orders` | **no** |
| 3L1X | 300 | yes | 0.0136 | `decoding_orders` | **no** |

`verify_legacy_comparability` returns `comparable: false` for all three and names the field.
Artifact: `benchmarks/study2_xray_legacy_comparability_k8_vs_k32.json`.

The correct statement is: **the primary association is at the K = 8 operating point, and Row B's
published figures are at K = 32; they are two operating points, not one number reproduced.**

What the comparison does show, descriptively:

| domain | published ρ (K=32) | this run ρ (K=8, draw 1) |
|---|--:|--:|
| 3DKM | +0.390 | +0.376 |
| 3L1X | +0.287 | +0.272 |
| 4G3O | +0.103 | **+0.044** |

3DKM and 3L1X barely move. 4G3O more than halves — and 4G3O is precisely the domain where the
K-sweep found association with experiment **still climbing in K** while 3DKM and 3L1X were flat
(ISSUES I-23). An independent run at a different K reproduces that pattern on the one domain
predicted to show it. That is corroboration of the K-sweep, and it is also a caution: the
reliability-based case for K = 8 (Study 1) does not imply association is K-insensitive.

A gap in the harness this exposed: `--verify-legacy` defaults to the legacy filename *at the
current K*, which does not exist, so all eleven domains recorded `checked: false` and the
mismatch was silent until I went looking. The default should fall back to any committed legacy
artifact for that domain regardless of K, since a differing-K comparison is informative and is
reported as such. Not changed in this step — recorded as a follow-up so the run's artifacts
stand as produced.

## 4. Finding 3 — the block bootstrap degenerates, and step 2.5 cannot be fed as designed

The residue-pair block bootstrap resamples **position-pair groups**. Across these domains the
300 doubles sit on **1 to 16** position pairs:

| position pairs | domains | block CI width |
|--:|---|--:|
| 1 | 5JRT, 1I2T | **0.0000** |
| 2 | 1F0M | 0.297 |
| 3 | 1LP1, 1ORC, 1TG0 | 0.512–0.800 |
| 4–16 | 1YU5, 4G3O, 1TUD, 3L1X, 3DKM | 0.395–0.703 |

**5JRT and 1I2T have exactly one position pair, so their block interval has zero width.** The
bootstrap is not broken — with one block there is nothing to resample, and zero width is the
honest answer to "how much does this vary across position pairs". But step 2.1's pipeline takes
each domain's standard error from `z_se_from_ci`, and a zero-width interval gives a standard
error of zero, which `meta_analyze` refuses outright (standard errors must be finite and
strictly positive). Three domains have ≤2 blocks, so for them the interval is barely meaningful
even where it is nonzero.

So **the meta-analysis cannot be run on all eleven domains as currently specified.** This is a
decision for step 2.5 and it needs stating plainly:

**I have already seen which way it cuts.** 1I2T (+0.304) and 5JRT (+0.335) both sit *above* the
median ρ of +0.272, so excluding them would **lower** the pooled estimate and the prediction
interval. The choice can therefore no longer be made blind, and anyone reading 2.5 should know
that. The honest options:

1. **Pre-register a minimum block count** (e.g. ≥5 position pairs) for the primary
   meta-analysis, report the excluded domains descriptively, and run all-eleven with a fallback
   standard error as a declared sensitivity. Principled regardless of direction; costs the
   primary stratum 6 of 11 domains at a ≥5 threshold, which at k = 5 drags the prediction
   interval back toward the small-k regime step 2.1 warned about.
2. **Keep all eleven and use a different standard error** for the degenerate domains — the
   individual-double bootstrap. That interval is narrower by construction because it ignores
   exactly the dependence the block bootstrap exists to capture, so it would *overweight* the
   two single-pair domains. Hard to defend.
3. **Treat position pairs rather than domains as the unit** for the association meta-analysis.
   A different estimand from the pre-registered one; worth considering, not a substitute.

My recommendation is (1) with the threshold chosen on a stated principle rather than on the
resulting k, and with the direction disclosure above carried into the write-up. It is the user's
call, and it should be made explicitly rather than absorbed into an analysis script.

## 5. Within-position-pair results, for step 2.2's test

Per-domain positive counts (position pairs with n ≥ 20): 1YU5 4/4, 3L1X 9/9, 1TG0 3/3, 1I2T 1/1,
5JRT 1/1, 1F0M 2/2, 4G3O 6/7, 1TUD 6/7, 1LP1 2/3, 1ORC 2/3, 3DKM 4/8 — **40 of 48 position pairs
positive across 11 domains**.

Eleven clusters puts the attainable clustered p-floor at 0.00098, so unlike Row B's three
domains a cluster-level claim is now resolvable. The test itself belongs to 2.5.

## 6. Runtime — my estimate was 2× low

| | |
|---|--:|
| Predicted (step 2.3) | 1.8 h |
| **Actual scoring time** | **3.59 h** |

Per-sequence-per-order throughput varied 5× across domains that are all 47–72 residues and
should be near-identical:

| domain | s/seq/order | | domain | s/seq/order |
|---|--:|---|---|--:|
| 5JRT | 0.031 | | 1TUD | 0.078 |
| 1I2T | 0.031 | | 1LP1 | 0.093 |
| 1F0M | 0.037 | | 1ORC | 0.137 |
| 1TG0 | 0.038 | | 3DKM | **0.166** |
| 3L1X | 0.038 | | | |
| 4G3O | 0.039 | | | |
| 1YU5 | 0.039 | | | |

The clean cluster at 0.031–0.039 is consistent with Study 1's fitted model; the four inflated
domains are host contention, the same failure Study 1 recorded in its §8 and the K-sweep before
it. Two separate causes of my miss: a throughput floor used as an estimate, and no allowance for
contention on a laptop doing other work. **The ICCs and correlations are wall-clock-independent**,
so the results are unaffected.

Revised figure for the NMR stratum: at ~20 min per domain, 32 domains is **≈10 h**, not the ~5 h
projected in the pre-registration.

## 7. Limitations

- **Single-draw associations are draw-sensitive at the ~0.1 level** (§2). Every per-domain ρ in
  the table above inherits that, and the table reports draw 1 by pre-registered choice.
- **One operating point.** K = 8, one checkpoint, one protocol. §3 shows association is not
  K-insensitive on at least one domain.
- **Two domains have a single position pair.** Their 300 doubles are one dependent cluster;
  nothing about those domains' uncertainty is estimable from position-pair resampling.
- **Tsuboyama only.** One lab, one technology, 47–72 residues, stability ΔΔG. Assay-family
  generalization remains open, as pre-registered.
- **`DMS(WT) = 0` is still an unverified convention**, unchanged from Row B; all primary readouts
  are offset-invariant.
- **No experimental-validity claim.** Reliability is self-consistency and this association is
  with measured ΔΔG epistasis on small domains. Nothing here says a higher-scoring sequence is a
  better protein.

## 8. Artifacts

- `benchmarks/score_only_epistasis_study2_{4G3O,1TG0,1F0M,3DKM,1ORC,1LP1,1TUD,5JRT,3L1X,1I2T,1YU5}_n300_k8_d5_s37-41_v2.json`
  — per domain: config and config hash, the batch's sequence-list SHA-256, provenance, structure
  hashes, all five draws' rows, and the full analysis (primary association, per-draw
  associations and spread, mean-of-draws, ICC(1,1) and ICC(1,5), the two two-draw comparisons,
  exploratory disattenuation, within-pair results, `meta_inputs`).
- `benchmarks/score_only_epistasis_study2_xray_index_n300_k8_d5_s37-41_v2.json` — selection
  record (11 qualifying, cap did not bind) and per-domain `meta_inputs` for step 2.5.
- `benchmarks/study2_xray_legacy_comparability_k8_vs_k32.json` — the §3 comparison.
- Run log: `study2_xray_run.log` (scratchpad; not durable).

## Next

NMR stratum, 32 domains, ≈10 h — the first exercise of the model-0 ensemble path on real data.

Then step 2.5, which needs the §4 decision made explicitly before any pooling is run.
