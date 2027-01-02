# ProPredict process guide

[Project overview](../README.md) · [Architecture](../README.md#architecture) · [Benchmark notebook](../benchmarks/BENCHMARKS.md) · [Issue log](../ISSUES.md)

Use **Quick answer** to jump to a decision or result. Open a **chapter** to trace
the work behind it. The numbers in the chapter titles give a reading order.
Task numbers inside each chapter come from the original plans.

| Chapter | Quick answer |
| --- | --- |
| [1. Builds and pipeline](#1-builds-and-pipeline) | [What replaced the requirements files?](pyproject-adoption.md) |
| [2. Prediction backends](#2-prediction-backends) | [What did the pipeline add over Boltz alone?](pipeline-vs-boltz-benchmark.md#headline) |
| [3. Single-site scoring](#3-single-site-scoring) | [Why did repeated scans disagree?](mutation-determinism-fix.md#the-bug) |
| [4. Combinatorial search](#4-combinatorial-search) | [What did Phase 2 actually test?](phase2-task-5-ablation.md) |
| [5. Research results](#5-research-results) | [Do the stability results generalize to another protein?](rowC-study2-step5-aggregation.md#1-the-answer) |
| [6. Capture and replay](#6-capture-and-replay) | [How do attempts, candidates and decisions differ?](candidate-contract.md#what-changed) |
| [7. Reference review](#7-reference-review) | [Why did the pilot prioritize PLINDER?](pocket-source-report.md) |
| [8. Grouping and split feasibility](#8-grouping-and-split-feasibility) | [What blocks the proposed split?](pocket-pilot.md#december-31-2026--grouping-and-feasibility-decision) |

**Following the pocket pilot?** Start with the [decision log](pocket-pilot.md).
Chapter 6 explains what a run records, chapter 7 covers which references can
support a comparison, and chapter 8 examines how many independent groups remain.
Expand the evidence lists in chapters 7 and 8 to open the data files directly.

## 1. Builds and pipeline

The [backend migration plan](../nextsteps.md#phase-4-cleanup-and-hardening) explains the 4.x task numbers.
For installation today, see the [quick start](../README.md#quick-start).

| Topic | Read in order |
| --- | --- |
| Dependency history | [4.1 Requirements split](4.1-requirements-split.md) → [Project metadata and Ruff](pyproject.md) → [Docker and Modal switch to pyproject.toml](pyproject-adoption.md) |
| Runtime environments | [Celery worker rebuild and ESMFold weights](worker-image-rebuild.md) · [Modal package snapshot](modal-image-freeze-2026-11-16.txt) |
| Orchestration | [4.4 Core unit tests](4.4-orchestrator-unit-tests.md) → [4.5 Simulation validation](4.5-simulation-validation.md) → [4.6 Celery and Modal progress reporting](4.6-progress-reporting.md) |
| Ligand support | [5a Ligand tests](mutation-task-5a-ligands-tests.md) → [5c GNINA integration tests on Modal](mutation-task-5c-gnina-modal.md) |
| Membrane support | [5b Membrane tests](mutation-task-5b-membrane-tests.md) → [CHARMM36 force field correction](charmm36-lipids-fix.md) |

Tasks 5a–5c came from the [hardening plan](../mutation-plans/Process-plan-hardening%20%281%29.md).
The rest of that task sequence is in [chapter 3](#3-single-site-scoring).

## 2. Prediction backends

- **Build identity.** [Boltz version pin](boltz-version-pin.md) → [Record the build on predictions and benchmarks](backend-build-stamping.md) → [ProteinMPNN version pin](proteinmpnn-version-pin.md) → [Boltz weights in the Modal image](boltz-weights-baking.md).
- **Boltz output and inputs.** [Affinity key and units](boltz-affinity-key-fix.md) and [homodimer support](boltz-homodimer-support.md) explain the fixes referenced in [Row A](#5-research-results).
- **Pipeline quality.** The [pipeline vs. Boltz comparison](pipeline-vs-boltz-benchmark.md) attributes most of the observed gain on 15 targets to ESMFold. The July 30 run supersedes the first run in the appendix.

## 3. Single-site scoring

[Master plan](../mutation-plans/Process-plan-master.md) · [Original scan proposal](../mutation-plans/Process-plan-mutation-scan%20%281%29.md) · [Reproducibility plan](../mutation-plans/Process-plan-determinism-fix.md)

| Question | Write-ups |
| --- | --- |
| What was built and tested first? | [0 Configuration](mutation-task-0-config.md) → [1 Mutation scan](mutation-task-1-mutation-scan.md) → [2 ProteinGym validation](mutation-task-2-validation-gate.md) |
| How did the agent change? | [3 Apply mutation](mutation-task-3-apply-mutation.md) → [4 Stale clash counts](mutation-task-4-num-clashes.md) → [6 Scan tool and container access](mutation-task-6-scan-mutations-tool.md) |
| Which checkpoint was chosen? | [7 Checkpoint comparison](mutation-task-7-checkpoint-benchmark.md) includes the rerun after the seed fix. |
| Can a run be repeated? | [Seed handling fix](mutation-determinism-fix.md) → [End-to-end determinism check](determinism-gate.md) |

If scores changed with **batch composition**, see the separate
[`score_only/v2` investigation](mutation-scoring-consistency.md) in the research sequence.

## 4. Combinatorial search

The [Phase 2 plan](../mutation-plans/Process-plan-phase2.md) extends the single-site work to
combinations. The final comparison used a synthetic test. [Chapter 5](#5-research-results)
covers the separate studies with experimental measurements.

| Phase 2 | Write-ups |
| --- | --- |
| Design | [P2-0 Configuration and schema](phase2-task-0-config-schema.md) → [P2-1 Scoring functions](phase2-task-1-oracle-module.md) → [P2-2 AdaLead-lite](phase2-task-2-adalead.md) |
| Integration | [P2-3 Refold validation](phase2-task-3-refold-funnel.md) → [P2-4 Agent tool and CLI](phase2-task-4-agent-tool-cli.md) |
| Evidence | [P2-5 Synthetic comparison with single-site stacking](phase2-task-5-ablation.md) |
| Separate prototype | [QM/MM oracle](qmmm-oracle-tier3.md) documents the tested interface and the unimplemented physics calculations. |

## 5. Research results

Older notes cite `research_plan/row*.md`. The plan links below point to their
current locations in `research_plan/epistasis-study/`.

| Study plan | Question | Results and revisions |
| --- | --- | --- |
| [Row A](../research_plan/epistasis-study/rowA-boltz-affinity-invariance.md) | Did predicted affinity reflect the measured differences? | [Affinity invariance result and limits](rowA-affinity-invariance-result.md) |
| [Row B](../research_plan/epistasis-study/rowB-score-only-epistasis.md) | Do combinations depart from the sum of individual effects? | [Model epistasis](rowB-score-only-epistasis.md) → [Experimental stability comparison](rowB-step2-stability-arm.md) → [Batch sensitivity fix and v2 rerun](mutation-scoring-consistency.md#6-the-rerun) |
| [Row C](../research_plan/epistasis-study/rowC-reliability-generalization.md) | How far do the findings extend? | [Study 1 · Repeatability](rowC-study1-reliability-generalization.md) → [Study 2 · Generalization across proteins](rowC-study2-step5-aggregation.md) |

**Reading the Row C result.** Study 1 compared the model with itself. Study 2
found a positive average association in the primary X-ray analysis, but the
prediction interval for a new domain included zero.

### Row C Study 2 in order

1. **Scope** — [2.0 Domain eligibility and corrected counts](rowC-study2-step0-domain-eligibility.md).
2. **Statistics** — [2.1 Prediction interval](rowC-study2-step1-meta-analysis.md) and [2.2 Domain-clustered sign test](rowC-study2-step2-clustered-sign-test.md).
3. **Data collection** — [2.3 Repeated draws](rowC-study2-step3-harness.md), [2.4 X-ray results](rowC-study2-step4-xray-run.md) and [2.4b NMR results](rowC-study2-step4b-nmr-run.md).
4. **Interpretation** — [2.5 Cross-domain aggregation and sensitivity checks](rowC-study2-step5-aggregation.md).

## 6. Capture and replay

[Study audit](../research_plan/pocket-reliability/ProPredict_Branch_and_Study_Audit.md) · [Implementation plan](../research_plan/pocket-reliability/ProPredict_Pipeline_Reliability_Implementation_Plan.md) · [Pocket research plan](../research_plan/pocket-reliability/ProPredict_Pocket_Reliability_Research_Plan.md)

| Issue | What each stage contributes |
| --- | --- |
| #11 · Record | The [candidate contract](candidate-contract.md) defines the records. [Candidate capture](candidate-capture.md) explains how the worker saves attempts, outputs and decisions, including failures. |
| #12 · Replay | [Offline evaluation](pocket-evaluation.md) verifies a saved run and joins independent labels. The [shared fixtures](../tests/fixtures/candidate_contract/README.md) illustrate the checks. |
| #13 · Compare | [Pilot feasibility](pocket-pilot.md) tracks attempts and decisions. [Pocket scoring](pocket-scoring.md) explains which reference data the comparison needs. |

Successful fixture replay established that the software could read the records.
The next two chapters cover the evidence needed to assess real systems.

## 7. Reference review

For the pilot's source decision, read the [source comparison](pocket-source-report.md).
For eligibility, start with the amendments in the [review policy](pocket-review-policy.md).
The earlier counts below describe different review populations.

| Review question | Evidence in reading order |
| --- | --- |
| What did the original files leave unclear? | [Deposited vs. processed references](pocket-deposits.md) → [Reader checks for components, numbering and assemblies](pocket-reader-review.md) |
| Which collections could fill the gaps? | [Source audit and search methods](pocket-source-audit.md) → [Source decision](pocket-source-report.md) → [Initial PLINDER review](plinder-review.md) |
| Why did the number of groups fall? | [Overlap comparison](pocket-overlap.md) → [Ligand links](pocket-ligand-links.md) → [Pair-level evidence](pocket-ligand-series.md) → [Blinded second review](pocket-ligand-second-review.md) |
| What did additional sources contribute? | [FoldBench](foldbench-review.md) → [Astex Diverse](astex-review.md) → [PLINDER expansion](plinder-expansion.md) |
| Where are the sources compared under one policy? | [Unified screening](pocket-unified-screen.md) supplies the review queue used in [chapter 8](#8-grouping-and-split-feasibility). |

<details>
<summary>Reference data · deposits, eligibility and source reviews</summary>

| Collection | Files |
| --- | --- |
| Initial queue | [Reference audit](pocket-reference-audit.csv) · [Deposits](pocket-deposits.csv) · [Source coverage](pocket-source-coverage.csv) |
| Reader checks | [Positions](pocket-reference-positions.csv) · [Alternates](pocket-reference-alternates.csv) · [Assemblies](pocket-reference-assemblies.csv) · [Termini](pocket-reference-termini.csv) |
| Review policy | [Component review](pocket-component-review.csv) · [Roles](pocket-component-roles.csv) · [Tiers](pocket-review-tiers.csv) · [Review mix](pocket-review-mix.csv) |
| PLINDER | [Revisions](plinder-pinned-revisions.csv) · [Routes](plinder-review-routes.csv) · [Review](plinder-review.csv) |
| FoldBench | [Screen](foldbench-screen.csv) · [Review](foldbench-review.csv) · [Labels](foldbench-labels.csv) · [Overlap](foldbench-overlap.csv) |
| Astex | [Screen](astex-screen.csv) · [Review](astex-review.csv) · [Labels](astex-labels.csv) · [Overlap](astex-overlap.csv) |
| PLINDER expansion | [Review](plinder-expansion-review.csv) · [Checks](plinder-expansion-checks.csv) · [Labels](plinder-expansion-labels.csv) · [Overlap](plinder-expansion-overlap.csv) · [Groups](plinder-expansion-groups.csv) |

</details>

<details>
<summary>Overlap data · ligand links and independent review</summary>

| Question | Files |
| --- | --- |
| Which groups overlapped? | [Labels](pocket-overlap-labels.csv) · [Counts](pocket-overlap-counts.csv) · [Ligand components](pocket-ligand-components.csv) · [Ligand counts](pocket-ligand-counts.csv) |
| What linked the pairs? | [Pairs](pocket-ligand-pairs.csv) · [Evidence](pocket-ligand-evidence.csv) · [Scenarios](pocket-ligand-scenarios.csv) |
| What changed on review? | [Blinded cases](pocket-ligand-blind-cases.csv) · [Second calls](pocket-ligand-second-calls.csv) · [Reconciliation](pocket-ligand-reconciliation.csv) · [Revised counts](pocket-ligand-reconciled-counts.csv) |

</details>

## 8. Grouping and split feasibility

**December 31, 2026 decision.** [Keep connected records together](pocket-pilot.md#december-31-2026--grouping-and-feasibility-decision).
Of the 613 records in primary review, 586 belong to one connected group.
That leaves [27 outside it](pocket-dimensions-outside.csv), too few to fill the
proposed 60/60/120 partitions under this rule. All 613 remain available for
review. The pilot has no enrolled systems or assigned splits.

1. [Unified screen](pocket-unified-screen.md) — where the 613 records came from and why the earlier group counts differ.
2. [Grouping audit](pocket-group-audit.md) — how indirect links through other records connect 586 cases.
3. [Diversity and split boundaries](pocket-dimensions.md) — why protein, pocket and ligand diversity can coexist within one group.
4. [Partition trials](pocket-partition-trial.md) — what alternative grouping rules would change. These comparisons left the decision above in place.
5. [Ligand crossings](pocket-ligand-crossings.md) — why three broader components span trial pools.
6. [Review of 45 c0 pairs](pocket-c0.md) — matching depositions and testing grouping evidence.

<details>
<summary>Grouping data · review queue, audit, coverage and partition trials</summary>

| Topic | Files |
| --- | --- |
| Unified screen | [Summary](pocket-unified-summary.csv) · [Named sets](pocket-unified-named.csv) · [Queue](pocket-unified-queue.csv) · [First reviews](pocket-unified-first-reviews.csv) |
| Provenance | [Screen inputs](pocket-unified-provenance.json) · [Grouping inputs](pocket-unified-grouping.json) |
| Grouping audit | [Labels](pocket-group-labels.csv) · [Pairs](pocket-group-pairs.csv) · [Rule comparisons](pocket-group-ablations.csv) · [Cutoffs](pocket-group-cutoffs.csv) · [Boundary cases](pocket-group-boundary.csv) |
| Diversity | [Members](pocket-dimensions-members.csv) · [Coverage](pocket-dimensions-coverage.csv) · [Named comparisons](pocket-dimensions-named.csv) |
| Split constraints | [Capacity](pocket-dimensions-capacity.csv) · [Outside cases](pocket-dimensions-outside.csv) · [Sparsity](pocket-sparsity.csv) · [Bridges](pocket-sparsity-bridges.csv) |
| Alternatives | [Partition trial](pocket-partition-trial.csv) · [Similarity scores](pocket-partition-scores.csv) |
| Ligand crossings | [Components](pocket-ligand-crossings.csv) · [Paths](pocket-ligand-paths.csv) · [Protection trials](pocket-ligand-protection.csv) · [c0 sensitivity](pocket-ligand-sensitivity.csv) · [45 pairs](pocket-ligand-c0-review.csv) |
| c0 review | [Record pairs](pocket-c0-pairs.csv) · [Source annotations](pocket-c0-sources.csv) · [Structures](pocket-c0-structures.csv) · [Evidence](pocket-c0-evidence.csv) · [Trials](pocket-c0-trials.csv) |

</details>

[Back to the chapter list](#propredict-process-guide)
