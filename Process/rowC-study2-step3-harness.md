# Row C Study 2, step 2.3 — D-draw harness

**Date:** 2026-11-28
**Companions:** `research_plan/rowC-reliability-generalization.md` (Study 2),
`Process/rowC-study2-step0-domain-eligibility.md` (the 11 + 32 domains),
`Process/rowC-study2-step1-meta-analysis.md`, `Process/rowC-study2-step2-clustered-sign-test.md`.

## What this was

The first Study 2 step to touch the scoring harness. Steps 2.0–2.2 produced the domain set and
the two estimators; this one makes `benchmark_score_only_epistasis.py` able to produce what they
consume: D independent decoding draws per domain, no selection quota, strata kept apart, and
per-domain outputs shaped for pooling.

No scoring run and no cross-domain aggregation — both deliberately out of scope.

## 1. Decisions as run

**Primary association: draw 1 alone, decoding seed 37, fixed in advance.** That is the quantity
the pipeline actually produces (one scoring pass at K=8) and it keeps the number on the same
scale as Row B's published figures. The mean-of-five-draws correlation is reported separately,
along with **all five individual correlations and their spread** — the latter being a direct
measurement of how much a published per-domain correlation depends on which decoding orders
happened to be drawn, which is Study 1's lesson applied to association rather than reliability.

The mean-of-draws number is labelled in the artifact as "what D draws would buy", never as the
headline: it is a different estimand, worth five times the compute, and less attenuated, so
quoting it against Row B's +0.208 would show an improvement that is purely arithmetic.

**Single-draw reliability and average-of-five reliability are kept apart.** `icc_reliability` now
returns both: `icc` is ICC(1,1), the reliability of one draw, and `icc_mean_of_draws` is
ICC(1,D) by Spearman–Brown, `D·ICC/(1+(D−1)·ICC)`. They attach to different estimands and the
artifact says which is which in an `applies_to` block — ICC(1,1) to the primary single-draw
association, ICC(1,D) to the mean-of-draws one. On a synthetic panel with ICC(1,1) = 0.794,
ICC(1,5) = 0.951; swapping them would understate attenuation on the primary by a wide margin.

**Disattenuation stays exploratory**, in a block whose first field is the word EXPLORATORY and
whose second is the list of assumptions: classical test theory with independent equal-variance
additive errors; corrects for model decoding noise only, never experimental noise; the
`sqrt(reliability)` attenuation factor is derived for Pearson and applying it to Spearman is an
approximation; and a reliability estimate is itself noisy, so no interval is given for a
disattenuated value. Each correlation is paired with its own matching reliability, and a test
asserts the pairing rather than trusting it.

**Two "old" numbers, distinguished.** There are two different two-draw comparisons and they
answer different questions, so they are reported separately and labelled:

| field | varies | purpose |
|---|---|---|
| `full_panel_draws_1_2` | only the **number of draws** | apples-to-apples against the D=5 ICC on the identical panel |
| `subset_n_only_same_batch` | only the **sample size** | what the 60-pair subset size costs in precision |

Neither reproduces Row B's published 60-pair figure, and the artifact says so explicitly. The
published one scored **its own 61-sequence batch**; under `score_only/v2` the K decoding orders
are shared across a batch, so a 60-pair slice of a 300-pair batch is a different measurement, not
a subset of the same one. That distinction is easy to lose and is now carried in the data.

**Legacy comparability is measured, not assumed.** Draw 1 uses the same seed as the legacy main
batch, but an equal seed does not imply equal scores — a v2 score depends on batch composition,
so a legacy run with a different doubles count, sampling seed, protocol, K or checkpoint has a
different batch and legitimately different scores. `verify_legacy_comparability` loads the
committed artifact, compares `eps_model` on the shared mutants, and reports the maximum absolute
difference together with **every configuration field that differs, named**. It returns
`comparable` only when the scores match within tolerance *and* no configuration field differs.
The four outcomes — identical, same config but divergent scores, differing config, no shared
mutants — are each a test.

## 2. A bug found by reading the code

```python
known = dict(DOMAIN_CANDIDATES)
if args.dms_id not in known:
    sys.exit(f"--dms-id {args.dms_id} is not one of the known candidates: ...")
```

`DOMAIN_CANDIDATES` is Row B's hardcoded six. Of step 2.0's eleven eligible X-ray domains only
4G3O, 3DKM and 3L1X appear in it, so `--dms-id` on any of the other eight — 1TG0, 1ORC, 1LP1,
1TUD, 5JRT, 1I2T, 1YU5, 1F0M — exits with an error. A single-domain re-run is exactly what one
reaches for when a long run dies partway, so this would have bitten during 2.4. In the Study 2
path any **eligible** domain may be named, checked against the eligibility artifact rather than a
list in the source.

## 3. Selection — the ordering artifact is gone

`select_stability_domains`'s quota is replaced by a read of the committed step-2.0 artifact:
filter to the requested stratum, and if a `--max-domains` cap binds, draw among qualifiers **at
random under a recorded `--selection-seed`**. The full qualifying list is retained in the record
either way, so what was *not* run is as visible as what was.

Against the real artifact: X-ray 11, solution NMR 32, both 43 — matching step 2.0. The cap does
not bind for either stratum at current budgets, so all 11 and all 32 would run.

## 4. Stamping, schema, and refusals

`D` and the seed list enter both the filename stamp and the configuration hash:
`score_only_epistasis_study2_4G3O_n300_k8_d5_s37-41_v2.json`. A five-draw run therefore cannot
land on a two-draw artifact's name, cannot reuse one, and cannot overwrite one. Changing either
D or any seed changes the path and the config identity.

New schema `rowC-study2-stability/1`. An artifact at the old `rowB-stability-arm/1` schema is
**refused** rather than reinterpreted — the two-draw artifacts store one `eps_model` per pair and
this path stores D, so reading one as the other would silently yield a single-column matrix.

The two-draw replicate flags (`--mpnn-seed-b`, `--replicate-subset`, `--replicate-full`) belong to
the legacy arm and now **error** when combined with `--arm study2` rather than being silently
ignored. `--draws` below 3 is refused, with ISSUES I-23(b) as the reason.

Each draw's batch is asserted identical: the sequence list's SHA-256 is recorded, and the pair
ordering of every draw is compared to draw 0's before the matrix is built. A mismatch raises
instead of stacking different variants into one matrix row.

## 5. Shared row building, and why that is safe

`run_stability_domain` built its analysis rows inline; the Study 2 path needs the same arithmetic
D times. Rather than duplicate it, the loop is extracted to `_build_rows` and **both** paths call
it. It is pure bookkeeping — no seeds, no batch semantics — so sharing cannot make one caller's
numbers differ from the other's, and the legacy suite still passes unchanged. Whether the two
paths agree on *real* scores is a separate question, answered numerically by
`verify_legacy_comparability` rather than inferred from the shared code.

## 6. Cost for step 2.4

Five full-panel passes replace one pass plus a 60-pair replicate. At ~500 sequences per domain,
K=8, and the measured 0.030 s per sequence per decoding order for ~60-residue chains: ~10 min per
domain, so **≈1.8 h for the eleven X-ray domains** and ≈5 h for the 32-domain NMR stratum, which
is splittable. Consistent with the pre-registration's ~2 h line.

## 7. Limitations

- **The synthetic scorer in the tests is not ProteinMPNN.** It is deterministic in (sequence,
  seed) with a seed-dependent perturbation, which is enough to test bookkeeping, matrix
  alignment, reuse and refusal logic. It cannot validate that real draws are independent or that
  the real ICC is sensible; only 2.4 can.
- **Legacy comparability is only checkable where a committed artifact exists** — 4G3O, 3DKM and
  3L1X. The other eight X-ray domains have no published two-draw run to compare against, so for
  them `checked` is false and comparability is simply unknown rather than confirmed.
- **The legacy stability arm is untouched but now shares `_build_rows`.** The existing suite
  passes, but no committed legacy artifact was regenerated and byte-compared; that would be a
  stronger check and is not done here.
- **No NMR domain has been scored yet.** `trim_pdb_to_dms` takes model 0 of an NMR ensemble,
  which is conventional and arbitrary, and nothing in this step exercises it on a real ensemble.
- **`--draws` default is 5** and the seed list defaults to 37–41. Both are pre-registered, but
  neither is validated against anything here beyond the refusal rules.

## 8. Tests

29 in the new `tests/test_study2_harness.py`, with `_score_batch` and every outside boundary
monkeypatched — no weights, no GPU, no parquet. Selection: every qualifier when uncapped,
ineligible domains never selected, strata disjoint, a binding cap reproducible under its seed
with the full qualifying list retained and not equal to the first-k-in-order, unknown stratum
refused, a missing eligibility artifact pointing at step 2.0. Stamping: D and seeds in the name,
the seed-tag compaction, a five-draw name distinct from a two-draw one, path changing with D or
seeds, reuse only on a full config match, overwrite refusal without `--force`, old-schema refusal.
The run: five calls at the five seeds over a byte-identical sequence list, matrix shape and pair
alignment, misalignment raising. Analysis: draw 1 alone driving the primary association with the
mean-of-five reported separately, all five correlations and their spread, ICC(1,1) versus
ICC(1,5) distinct and labelled and matching Spearman–Brown, disattenuation flagged exploratory
with each correlation paired to its own reliability, the full-panel and subset-size comparisons
distinguished, `meta_inputs` complete and its interval usable by `z_se_from_ci`. Comparability:
all four outcomes. Plus a guard that no pooling key appears in a per-domain analysis.

One bug of mine, caught by the tests: `_seed_tag` used `zip(..., strict=True)` for pairwise
iteration, which raises on unequal lengths by construction. Pairwise iteration deliberately drops
the last element, so `strict=False` is correct there.

## Verification

409 passed, 6 skipped across the full suite except `test_api.py` (needs Postgres and Redis).
`ruff check .` and `ruff format --check .` clean.

## Next

Step 2.4 — run the eleven X-ray domains (~1.8 h), then the 32-domain NMR stratum (~5 h,
splittable). The first real check of three things the mocked tests cannot reach: whether real
draws give a sensible per-domain ICC, whether draw 1 reproduces the committed artifacts on the
three domains where a comparison exists, and whether the NMR path works on a real ensemble.

Then 2.5 — aggregation: `meta_analyze` on the per-domain correlations via `z_se_from_ci`, and
`clustered_sign_test` on the within-pair correlations clustered by domain. Both strata separately,
X-ray as the headline.
