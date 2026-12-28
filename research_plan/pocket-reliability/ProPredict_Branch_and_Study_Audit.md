# ProPredict implementation order and study review

**December 27, 2026** · Review of the [November 23 research plan](https://chatgpt.com/library?file_id=libfile_bc65a7466f288191bd2637904cb490a6&account_id=personal) and [December 1 implementation plan](https://chatgpt.com/library?file_id=libfile_5ab0adde060c8191b6b19856f55b5d24&account_id=personal). These are proposed amendments. Both originals remain unchanged.

**Make one shared change, then split into two short-lived branches.** The research plan defines what counts as success. The implementation plan provides the code to measure it. Both need the same definition of an attempted prediction, a candidate and a decision. A branch per document would duplicate that work.

## 1. Where to start

[PR #9](https://github.com/Adi0521/ProPredict/pull/9) is merged. I checked the remote branches and Git trees. [main at a9add5f](https://github.com/Adi0521/ProPredict/tree/a9add5fac03a50121505bd538452229eeb21b949) and [Epistasis-Study at 40eb860](https://github.com/Adi0521/ProPredict/tree/40eb860c41307adc58d308ebbea00671be28112b) have identical tracked files. Start from the latest `origin/main`. The work since the research plan’s `c4b8598` snapshot added study results without changing the prediction path.

| Order | Branch or PR | What must be true before it merges |
|---|---|---|
| 1 | `feat/candidate-contract` | One versioned format distinguishes attempt, candidate and decision. Shared recorded fixtures cover a complete complex, an incomplete result and a failed attempt. Existing API behavior stays compatible. |
| 2A | `feat/candidate-capture` | The runtime writes every attempted draw and its available outputs. Scores follow their exact coordinates. The new assessment logs decisions in shadow mode without changing live acceptance. |
| 2B | `bench/pocket-evaluation` | An offline reader scores the same fixtures, handles symmetry and failures, and keeps reference data out of runtime inputs. The pilot manifest and split rules are versioned. |
| 3 | `bench/pocket-pilot` | After both merges, replay the producer’s actual output through the evaluator. Confirm identical candidate lists for every comparison. Then conduct the 20-system feasibility pilot before freezing the protocol. |
| 4 | `bench/study-a` | Separate acceptance from selection. Choose the model on development data, set thresholds on calibration data and evaluate frozen policies once. |
| 5 | `feat/pocket-policy`, then `bench/study-b` | Promote only supported decisions behind a flag. Test the value of extra computation separately. Require independent evidence before enabling a router. |

### What PR 1 should define

- An attempt records system and invocation IDs, configuration fingerprint, seed, cache source, status, failure reason and cost. A failed call can yield zero candidates.
- A candidate records its own ID, attempt ID, optional parent, structure hash, chemical and assembly identity, output rank, raw confidence artifacts and units. One invocation can yield several candidates.
- A decision records candidate IDs considered, the selected ID if any, policy version, findings, skipped stages and outcome. Reference labels live in a separate offline table joined by system and candidate IDs with a hash check.

**Parallel ownership.** Give 2A the backend adapters, orchestrator and runtime tests. Give 2B the benchmark package, offline reference fixtures, protocol and evaluation tests. Assign one reviewer to shared schemas, dependency files and configuration. Send any format change through a small common PR with both readers tested. If 2A grows, split capture from shadow assessment so capture can land first.

After PR 1 merges, two agents can use separate worktrees from the same repository.

```bash
git fetch origin
git worktree add --no-track -b feat/candidate-capture ../ProPredict-capture origin/main
git worktree add --no-track -b bench/pocket-evaluation ../ProPredict-eval origin/main
```

Each branch opens a PR into `main`. Either may land first. Bring the second up to date with `main` and rerun the shared tests before merging. Create PR 3 from the integrated result. A solo developer can follow the same sequence with 2A before 2B.

**Independent work.** Handle epistasis reporting in a small documentation PR. Retain K=8 for the studied score. The [primary X-ray analysis](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/Process/rowC-study2-step5-aggregation.md) found a positive average correlation with a new-domain prediction interval spanning zero. The 40/48 figure counts position pairs with positive correlations. It cannot establish a mutation hit rate or validate a pocket threshold.

## 2. Fix these issues before collecting the pilot

The [committed results](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/pipeline_vs_boltz_results.json) show immediate acceptance for 14 of 15 paired protein-only cases. For 7VDM the chosen structure scored 81.47 mean pLDDT and 0.472 on the repository’s approximate TM measure, versus 0.769 for the available ESMFold alternative. Keep this as a regression example. The [benchmark](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/benchmark_pipeline_modal.py) used empty context, disabled the agent and compared different draws. It gives no estimate of ligand-pocket failure rates or repair benefit.

| Priority | What could go wrong | Required check |
|---|---|---|
| P0 | [The adapter](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/orchestrator/backends/boltz.py) reads only `model_0`. The [pinned Boltz writer](https://github.com/jwohlwend/boltz/blob/b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc/src/boltz/data/write/writer.py) sorts by confidence when available. | Distinguish invocation, seed, output rank and coordinate hash. For the first pilot, use four fixed single-sample invocations per system. Compare native scores across calls, since all four ranks are zero. Also test that a multi-output fixture preserves every rank and keeps rank-zero affinity scoped correctly. |
| P0 | [The mock](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/tests/test_boltz.py) supplies a per-token array in confidence JSON. The pinned writer puts token scores in NPZ and summaries in JSON. | Check recorded CIF, JSON and NPZ together. Preserve raw units, token mapping and aggregation. A 0.75 fraction equals 75 points on the same scale, but complex pLDDT and a protein Cα mean may describe different sets of atoms. |
| P0 | [The orchestrator](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/orchestrator/tasks.py) can reuse a whole cached response or choose a protein-only winner for a ligand request. It also collapses same-backend draws in the disagreement path. | Bypass the run cache during collection. Record retries, cache hits, duplicates and failures. Require the intended ligand and assembly before ranking. If no eligible result exists, record it and retain the system in the denominator. Compute agreement over all eligible draws. |
| P1 | [Scoring](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/orchestrator/scoring.py) records a clash penalty but gates on mean pLDDT. Both lower decision categories enter the same loop. Optional tools may be disabled independently. | Record the effective configuration and a reason for each stage skipped, attempted, failed or completed. Compare the old and proposed decisions on the same candidates. Do not increase retries to meet a utilization target. |
| P1 | An agent refold can replace coordinates while retaining old metadata. Relaxed B-factors can be misread as fresh confidence. | Return the full selected record. Create a child for transformed coordinates, invalidate affected metrics and preserve original confidence only as history. Keep those paths out of the first comparison until their tests pass. |

**First PR acceptance test.** A ligand request has a high-confidence protein-only result, a lower-confidence complete complex and one failed attempt. The shared reader must recover all three attempts, identify exactly one eligible candidate and reproduce its confidence and coordinate hash. Remove the complex and expect zero eligible candidates. In the integration test, change only the reference label and confirm that the runtime decision is unchanged.

## 3. Amend Study A before freezing the protocol

**Separate the questions with the same saved predictions.** Pick one primary comparison on development data. I recommend H1 because the motivating failure is accepting an unsuitable result. Keep H2 and the combined policy as separately reported comparisons.

| Question | Hold fixed | Change and measure |
|---|---|---|
| H1 · Should we accept this candidate? | Native selector and therefore the exact selected candidate per system | Compare a gate calibrated on native confidence with the proposed gate. Measure accepted error at prespecified matched coverage where attainable and separately report actual risk and coverage under frozen thresholds. |
| H2 · Did we pick the right candidate? | Candidate IDs, task eligibility and generation budget | Compare native and proposed selectors before any abstention. Report selected success across all attempted systems and how often a successful alternative was missed. |
| Combined · What does a user receive? | Inputs, budget and reference protocol | Recalibrate the gate for each selector’s output distribution. Report correct accepts, incorrect accepts, abstentions, technical failures and cost per attempted system. |

Use a mean-pLDDT ≥75 rule on the Boltz bank as a **restricted baseline**. A historical replay also needs the original mixed-model inputs, eligibility behavior and retry policy. The [native Boltz ranking](https://github.com/jwohlwend/boltz/blob/main/docs/prediction.md) already includes pLDDT, so an improvement over the restricted baseline alone is insufficient.

**Avoid credit for repeating a check.** Keep joint success as the practical endpoint. Compare A3 with native confidence plus the same mandatory validity checks. Separately report reference-only ligand and pocket coordinate accuracy, interaction recovery and the validity pass rate. If only validity improves, narrow the claim to validity. The [PoseBusters API](https://posebusters.readthedocs.io/en/latest/api.html) accepts a true ligand, so explicitly allow only deployment inputs at runtime.

**Freeze reference choices.** Specify receptor fitting atoms, chain correspondence, equivalent assemblies and ligand symmetry before comparison. Never align the ligand independently. Keep the 6 Å reference pocket and 1.5 Å backbone cutoff labeled as project choices. Report interaction recovery to expose errors hidden by backbone agreement, consistent with the complementary measures used in [CASP16](https://pmc.ncbi.nlm.nih.gov/articles/PMC12750038/). Separate blind and independently supplied sites. Group related proteins, pockets and ligand series across all sources before splitting.

**Reconcile the milestones.** Split implementation M3 into feasibility and evaluation. The pilot has 20 systems × 4 planned draws, giving 80 planned draws and at most 20 independent systems. Use it to verify completeness, mapping, missing data, runtime and score handling. Freeze endpoint definitions afterward. Use development for model choice and calibration for threshold choice. Preserve the locked evaluation for frozen comparisons. The proposed 60/60/120 split remains provisional.

## 4. What the proposed test can establish

Determine reference eligibility before prediction. Let N be all attempted eligible systems, A accepted systems, F known accepted failures and U accepted systems with unresolved outcomes. Report coverage A/N and the risk range from F/A to (F+U)/A. Use the pessimistic count F+U for the upper confidence bound. When A is zero, report zero coverage and undefined acceptance risk. A missing required ligand is a known failure if accepted.

At exactly 30% observed coverage, these are [one-sided exact 95% binomial upper bounds](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm) for a fixed rule and independent systems.

| Illustrative set | Accepted | Failures | Upper risk bound |
|---|---:|---:|---:|
| 60 systems | 18 | 0 | 15.33% |
| 120 systems | 36 | 0 | 7.98% |
| 120 systems | 36 | 1 | 12.51% |

The calibration set is for choosing a threshold. Its row only illustrates scale. With 36 independent accepts, passing the 10% bound requires zero errors. At 5% true risk that happens with probability 0.95³⁶, about **15.8%**. One error requires at least 46 independent accepts and two require 61. Related systems need a prespecified cluster-aware analysis. Observed coverage of 30% also does not establish a population lower bound of 30%.

**Decision before unblinding.** Keep 120 for an estimation study, or size a confirmatory study in advance using expected acceptance, failure rate, desired power and independent family counts. Never grow the test set until it passes. Use the prespecified risk–coverage curves for comparison without retuning deployment thresholds on test data.

## 5. Decide which work earns its cost

| What the saved candidates show | Next experiment |
|---|---|
| A good candidate exists but the selected one fails | Improve selection before buying more predictions. |
| The selected candidate fails and the gate accepts it | Improve detection and abstention. Measure lost correct accepts too. |
| No candidate succeeds | Separate incomplete systems from genuine prediction failures. Test whether additional computation actually helps. |
| A simpler baseline matches the new policy | Keep the simpler default and report the measured trade-off. |

For Study B, compare no action, extra sampling, fixed intervention, random eligible action and targeted routing from identical starts. Measure rescues and harms in pairs. Count assessor time, preparation, failed attempts and retries. Compare active methods at matched budgets and report the cost of doing nothing. If Study A results informed routing, reserve fresh evaluation families for B and recalibrate the final routed policy. Otherwise freeze both protocols before opening any shared holdout.

Validate simulation integrity before any simulation-dependent comparison. It need not block the initial offline Study A. Evaluate the agent only after a deterministic comparator exists, with the same final checks and resource limits. Leave condition-specific Study C for separate matched evidence.

---

**Scope of this review.** Three independent reviews covered code architecture, statistical design and evaluation methods. I checked the branch history, pinned writer, stored benchmark results and exact-binomial calculations. No production changes, branch creation, model runs or new scientific results are implied.
