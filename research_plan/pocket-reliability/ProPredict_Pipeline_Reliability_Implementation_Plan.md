# ProPredict: Pipeline Reliability Implementation Plan

**Date:** December 1, 2026  
**Status:** Proposed implementation sequence; source and committed results reviewed. No production code changed and no new model or MD experiments launched.  
**Baseline:** `main` at `a9add5fac03a50121505bd538452229eeb21b949` (PR #9), incorporating `Epistasis-Study` at `40eb860c41307adc58d308ebbea00671be28112b`. These two branch tips have identical tracked file contents at review time.  
**Companion:** [ProPredict_Pocket_Reliability_Research_Plan.md](https://chatgpt.com/library?file_id=libfile_bc65a7466f288191bd2637904cb490a6&account_id=personal), November 23. This document translates that research direction into implementation steps; it does not silently replace its protocol, expand its claims, or revise its locked evaluation procedure.

## 1. Objective and scope

Given a protein sequence, a defined ligand, and relevant context, determine whether a particular predicted pocket and ligand pose are sufficiently supported for the intended use; identify the reason for uncertainty; run additional computation only when there is a justified action to test.

The immediate deliverable is a trustworthy assessment and acceptance system. Targeted repair follows evidence that the assessment works. Modeling pH, temperature, and other environmental effects remains a later extension requiring independent validation.

Success is lower error among accepted candidates at comparable coverage and cost, or comparable quality at lower cost. More tool calls and higher pLDDT are not success criteria by themselves.

Initial scope follows the existing research plan: soluble protein systems, a representable biological assembly, and one defined noncovalent small-molecule ligand. Membranes, unsupported metal coordination, covalent ligands, and unusual chemistry remain explicitly labeled extension strata. The generic prediction API can continue serving other inputs, but a pocket-reliability claim applies only within the evaluated scope.

Mutation design is a separate task. The reliability workflow must preserve the requested sequence; mutation tools cannot be used as a way to make a difficult prediction pass acceptance.

## 2. What changed since the earlier review

### 2.1 Repository state

The epistasis research is now merged into `main`. Relative to the earlier `bdf2d9c` snapshot, changes include new reliability and epistasis harnesses, statistical estimators, tests, research protocols, and committed results. Within `orchestrator/`, `models/`, and `api/`, tracked contents are unchanged. `config.py` gained explanatory comments; its decoding-order default remains 8.

Consequently, the earlier pipeline diagnosis still applies:

- Standard acceptance in `compute_post_processing` depends on mean pLDDT alone. The calculated clash penalty is not part of that decision.
- Initial selection maximizes mean pLDDT across backends.
- Standard routing does not consume structural disagreement, including disagreement between seeds from the same backend.
- The Boltz adapter does not expose the full confidence evidence needed for downstream pocket assessment.
- Relaxation is still evaluated through a pLDDT-oriented loop and an ESMFold-specific B-factor parser.
- The agent returns updated coordinates without returning a complete replacement prediction and sequence state.
- MD and agent execution do not share an enforced final acceptance contract.

### 2.2 New epistasis evidence

| Study | Current evidence | Implementation implication |
|---|---|---|
| Study 1: score repeatability | All 16 tested X-ray backbones pass the prespecified K=8 rule for the ranked single-mutant score; ICC(1,1) is approximately 0.985–0.997. | Retain K=8 as the current operating point. Retire old blanket recommendations for K>=32. |
| Study 1: lower K | K=2 passes the same reliability rule on 15/16 backbones; the remaining backbone passes at K=4. | Lower K is a possible optimization, but require an objective-specific accuracy comparison before changing production defaults. |
| Study 2: scope | 11 X-ray and 32 solution-NMR domains, 300 double mutants per domain, five decoding draws at K=8. | Preserve the new artifacts and their stratum/seed/protocol metadata. Do not rerun the entire study merely to start pipeline work. |
| Study 2: primary X-ray meta-analysis | Eight domains survive the standard-error eligibility screen. Pooled correlation is approximately +0.298; mean CI [+0.037,+0.521]; new-domain PI [-0.396,+0.775]. | A positive average association does not support a calibrated epistasis predictor for an arbitrary next domain. |
| Study 2: within-pair association | Positive correlations in 40/48 X-ray position pairs and 85/103 NMR pairs. X-ray domain-clustered sign-flip p=0.0009765625. | Evidence for a positive association in the tested corpus; not a mutation hit rate or proof of beneficial proposals. |
| Study 2: secondary NMR analysis | Sixteen domains enter the primary meta-analysis after screening; its positive PI is not robust to the all-domain sensitivity, which itself uses problematic independence assumptions. | Treat generalization as unresolved. Keep NMR secondary and separate from X-ray. |

The operating point and estimand must be explicit: Study 1 concerns `f(mut)-f(WT)`, while Study 2 concerns the four-term epistasis contrast. Five-draw averages are separate, more expensive outputs. They must not be presented as the same operating point as the primary single draw, or as direct reproduction of earlier K=32 results.

### 2.3 Claim boundaries to retain

1. Numerical repeatability does not establish structural accuracy or biological utility.
2. A positive correlation is not sign-classification accuracy, top-k enrichment, or measured benefit of selected mutations.
3. Epistasis association does not establish incremental utility over an additive mutation-selection baseline.
4. The current experiments do not validate a pocket-acceptance threshold.
5. The current study uses one assay source; its generalization scope is not all proteins, assays, or functions.

## 3. Execution sequence

Implement each milestone as reviewable changes with a short `Process/` write-up. Preserve `_run_prediction_core(request_data: dict, progress_cb=None)` as the shared entry point. Put new configuration in `config.py` and `.env.example`; retain optional dependency gates. Do not start by rewriting the whole orchestrator.

### M0 — Close out the epistasis result and freeze the baseline

**Purpose:** start the next study from an accurate account of what is already known.

**Work**

- Add a concise current-result summary linking Study 1, both Study 2 strata, and the final aggregation artifact.
- Update stale recommendations in `ISSUES.md`, `config.py` comments, and older claims where necessary. The default is already K=8; no default change is needed.
- Clarify the association-versus-benefit distinction in reporting. If useful mutation selection is a future claim, specify a separate held-out proposer benchmark against additive and random baselines, including precision/enrichment and calibration.
- Preserve A3 as an amendment made after effects had been inspected; retain both screened analyses and sensitivity results.
- Remove unsupported claims that model-0 NMR selection has negligible effect: varying decoding draws at a fixed backbone does not measure variation across NMR ensemble structures. That question needs its own experiment if pursued.
- Record the current deployment configuration and versioned baseline behavior before changing routing. Do not print credentials or commit runtime secrets.
- Keep historical cases such as 7VDM as development regressions, not untouched final-test examples.

**Deliverable:** current evidence summary, corrected documentation, baseline manifest, and an explicit separation of the mutation and pocket-reliability tracks.

**Exit:** all forward-facing claims identify their estimand, operating point, scope, and limitation. No repeat GPU sweep required.

### M1 — Make candidate identity, metrics, and provenance trustworthy

**Purpose:** ensure an assessment describes the actual coordinates and chemical system returned to the user.

**Primary files:** `models/schemas.py`, `orchestrator/backends/boltz.py`, `orchestrator/backends/esmfold.py`, `orchestrator/tasks.py`, `orchestrator/agent.py`, `orchestrator/ensemble.py`.

**Work**

- Introduce a candidate identity alongside existing response fields: candidate ID, parent ID, sequence/assembly/ligand identity, coordinate hash, producer/build, seed, MSA configuration, transformation history, and modeled conditions.
- Retain canonical structural and ligand chemistry information sufficient for reliable atom mapping. Existing PDB output can remain for compatibility, but conversion must not silently erase ligand identity, charge, stereochemistry, or assembly information used by an assessor.
- Parse native confidence from the pinned backend's real outputs, with explicit 0–1/0–100 and Angstrom/nanometer handling. Carry relevant pTM, interface confidence, PAE, and per-residue/per-token mappings when supported. Unsupported evidence remains absent with a reason.
- Add small recorded-output fixtures from actual backend output schemas. Check parsed values against known records rather than only against invented confidence dictionaries.
- Return the agent's full selected candidate and sequence state. A refold must not inherit the previous backend's scores, seed, or affinity as if they were newly measured.
- Treat relaxation as a coordinate transformation. Preserve original predictor confidence as historical metadata; do not infer a new confidence improvement from the relaxed PDB B-factors.
- Use chain-aware residue and atom identities, sequence correspondence, and symmetry-aware mappings where needed. Return explicit mappings with disagreement arrays.
- Include pipeline/policy/backend configuration identity in cache keys. Cache candidate artifacts separately from a run's ID and final assessment where practical.

**Meaningful checks**

- Agent refold updates coordinates, sequence, score provenance, backend and seed consistently.
- A homodimer with overlapping residue numbers does not collapse its two chains during assessment.
- A missing confidence field or unavailable assessor becomes `unassessed`, not a passing zero.
- Changing a candidate's coordinates invalidates coordinate-dependent metrics.
- Changing policy/backend settings does not return an old cached decision as a fresh result.

**Deliverable:** versioned candidate record, reliable parsers/mappings, corrected return boundary and cache identity.

**Exit:** one monomer and one representable protein–ligand/assembly fixture can complete the data path without mismatched identity or stale metrics. This is a prerequisite for interpreting later scores.

### M2 — Add a shared pocket assessment, initially without changing routing

**Purpose:** observe failure types before declaring new acceptance thresholds.

**Proposed files:** `orchestrator/assessment.py` for metric collection; `orchestrator/policy.py` for explicit decisions; small schema additions. Existing modules remain adapters to these shared functions.

**Assessment structure**

| Evidence | Examples | Interpretation |
|---|---|---|
| Task completeness | Required protein copies, ligand identity, missing pocket atoms, mapped constraints | Whether this candidate answers the submitted task at all |
| Native confidence | Global/local pLDDT distribution, pocket-local confidence, available PAE/interface metrics | Predictor uncertainty, with backend provenance |
| Protein geometry | All-atom clashes, chain breaks, relevant torsion/rotamer checks | Physical plausibility, not coordinate correctness |
| Ligand chemistry and geometry | Identity, stereochemistry, internal geometry, receptor overlap | Pose validity, not proof of a correct binding mode |
| Independent protein accuracy | One pilot-selected estimator from the existing research plan | Complementary evidence about protein coordinates; ligand accuracy is a separate question |
| Candidate agreement | Local pocket/contact agreement and ligand pose clusters across seeds/backends | Alternative hypotheses, accounting for correlated predictions |
| Conditions | Requested, actually modeled, and unmodeled pH/temperature/ions | Limits of the assessment claim |

Each measurement records value, units, scope, status (`measured`, `unavailable`, `failed`, or `not_applicable`), assessor version/configuration, and candidate hash. Avoid an arbitrary weighted sum such as pLDDT minus a fixed penalty per clash.

**Pocket definition:** distinguish a site supplied independently by the user from a neighborhood inferred from the predicted ligand. A misplaced predicted ligand can produce a well-packed but wrong neighborhood. Experimental pocket coordinates belong only to the evaluator unless explicitly studying a privileged site-annotation arm.

**Shadow operation:** run the existing policy and the new assessment on the same candidate bank; record how they differ without silently changing production acceptance. Keep assessor failures visible in end-to-end results.

**Deliverable:** assessment table and per-candidate explanation of measured defects, uncertainty, and missing evidence.

**Exit:** the assessors run on curated fixtures, geometry perturbations and missing-component cases; real candidate pools show interpretable measurements and measured cost. Synthetic defects validate plumbing, not scientific accuracy.

### M3 — Calibrate acceptance and selection on a protein–ligand pilot

**Purpose:** establish which evidence detects bad pockets and which selects better candidates.

**Initial scale:** retain the parent research plan's 20-complex feasibility pilot. Use it to amend feasibility assumptions before larger runs, not to produce a final generalization claim. Its proposed development/calibration/locked-evaluation counts remain 60/60/120, subject to a documented feasibility amendment.

**Work**

- Pin dataset release, biological assemblies, ligand chemistry, reference quality, allowed inference inputs, and split rules.
- Keep protein/pocket relatives, related ligand series, all seeds and all chemical-state variants together across splits. Record unknown training overlap rather than assuming novelty.
- Generate a shared fixed candidate bank. Compare selection/assessment policies on identical candidates before testing additional compute.
- Distinguish ESMFold's protein-only use from a full co-folding candidate: an apo protein is not a complete protein–ligand result. Any docking or pose-transfer step must be explicit and costed.
- Compare historical mean-pLDDT policy; a stronger model-specific confidence baseline; local confidence/interface features; added geometry/chemistry; one independent protein evaluator; and added ensemble evidence.
- Evaluate selection and acceptance separately. A selector may choose the least bad candidate while every candidate remains unsuitable.
- Freeze the main policy on development data and its operating threshold on calibration data before inspecting locked evaluation outcomes.

**Endpoints**

- Symmetry-aware ligand pose error after validated receptor correspondence; pocket-local coordinate accuracy; chemical/physical validity; and a prespecified joint success endpoint.
- Error among accepted candidates versus coverage, with uncertainty. Report abstention and technical failure alongside accuracy.
- Selection regret relative to the best candidate in the fixed bank.
- Family/system-level uncertainty and subgroup performance; no treating seeds or atoms as independent test systems.
- Runtime, GPU/CPU use, assessor overhead, and failed attempts.

Use the parent plan's provisional endpoint definitions and operating targets as working choices. Verify them during the pilot and freeze any amendments before the final evaluation; do not tune a threshold to make the desired fraction accept.

**Deliverable:** pilot report, frozen dataset/evaluation manifests, baseline comparison, and a calibrated candidate policy if supported.

**Exit:** an additional evidence family demonstrates held-out benefit over the strongest applicable baseline, or is removed from the default. If the panel is too small, report a pilot rather than a validated acceptance guarantee.

### M4 — Route by diagnosed failure and validate each action

**Purpose:** make downstream computation useful, with action-specific success criteria.

The same assessment and final validator govern both fixed and agent execution. The LLM may propose eligible actions and explain the evidence; it cannot override required checks or turn missing evidence into acceptance.

| Diagnosis | Eligible action to test | Required success evidence |
|---|---|---|
| Local geometry defect; otherwise plausible candidate | Restrained minimization/relaxation | Geometry improves without degrading reference pocket/pose accuracy or distorting reliable regions |
| Several conflicting candidate pockets/poses | Additional samples; different supported information/settings; separately labeled docking arm | Improved final selected candidate at comparable total compute |
| Missing justified assembly partner or cofactor | Rebuild the intended system | Correct input identity and assembly, followed by reassessment |
| Uncertain local side chains | Targeted side-chain sampling or local refinement | Pocket-specific improvement while preserving supported surroundings |
| Unresolved protonation/tautomer assumptions | Enumerate justified alternatives | Assumption sensitivity identified; correctness claimed only with external evidence |
| Likely disorder away from the required pocket | Qualify the structural claim | Avoid unnecessary rigidification or speculative mutation |
| No informative eligible action, unavailable tool, or exhausted budget | Return unresolved with reasons | Explicit remaining uncertainty and reproducible stopping condition |

**Do not use a pLDDT plateau as the universal stop rule.** Geometry repair stops on relevant geometry/displacement criteria; sampling stops on its action/compute budget and evidence gained; condition exploration stops on a prespecified set of justified assumptions. Keep initial candidates and report regressions as well as rescues.

Run a paired action study from identical starting candidates: no extra work; extra sampling only; a fixed refinement protocol; targeted routing; and randomized routing over the same eligible actions. Account for assessment, preparation, failures and retries in total cost. An offline best-action oracle is a headroom diagnostic only.

**Deliverable:** deterministic router, structured decision trace, bounded action execution, and action-level harm/rescue/cost results.

**Exit:** the targeted policy improves held-out outcomes or obtains comparable quality at lower compute. If extra sampling explains the gain, say so. Disable default actions that do not earn their cost.

### M5 — Validate the simulated system, then study conditions

**Purpose:** make MD a scientifically interpretable action rather than a generic acceptance ritual.

Before MD contributes to a decision, inspect the actual constructed system for ligand atom mapping, chemical identity, coordinates, parameters, charge, bonded terms, assembly, solvent and requested conditions. Preserve the co-folded pose; any redocking is a new candidate. A ligand parameter file being loaded does not by itself prove correct integration.

Keep four outcomes distinct: preparation completed; integration remained numerically sane; the candidate stayed near its starting structure; independent evidence supports a correct pocket/pose. Neither short-run stability nor finite energy alone establishes the fourth.

On a small prespecified subset, test replicated protocols with matched starting systems. Set duration and repeat counts after measuring feasibility; the parent plan's three-replicate, up-to-10-ns example is a pilot proposal, not proof of adequate sampling. Define representative-frame selection without consulting reference coordinates.

For later pH/temperature work, record supplied versus modeled conditions and use condition-matched experimental evidence. Start with justified protein/ligand protonation and tautomer alternatives. Do not call alternative-state sensitivity a correct conditional structure, and do not equate physical temperature with a diffusion sampling parameter.

**Deliverable:** simulation-integrity report, bounded MD action pilot and, later, named conditional case studies.

**Exit:** any scientific claim is supported by independent evidence for the tested systems. Otherwise report preparation feasibility or sensitivity only.

## 4. Shared result and decision contract

Keep operational job status separate from scientific assessment. A job can complete successfully and return an unresolved pocket.

Suggested assessment outcomes, adapted to existing response compatibility:

- `supported_within_scope`: the specific candidate meets a calibrated policy for the stated use and modeled system.
- `additional_action`: a diagnosed issue has an eligible, budgeted action.
- `unresolved`: uncertainty remains or required evidence is absent; include reasons.
- `invalid`: the candidate/system fails task-integrity requirements.

These are proposed meanings, not validated biological categories. Existing `accept/refine/escalate` fields can be mapped at the boundary during migration rather than breaking clients immediately.

Every decision should identify candidate hash, policy version, task scope, assessed region, findings, missing evidence, requested/modeled conditions, action eligibility, action history, resource use and stop reason. Candidate-specific metrics must be recomputed after coordinate changes; original predictor scores remain attached to their original prediction.

## 5. First implementation slice

Start with **M0 documentation closeout, then M1 candidate integrity**. The first code change should be small enough to review independently:

1. Return the agent's complete selected candidate and sequence state.
2. Preserve existing API fields while adding candidate identity and metric provenance.
3. Remove the interpretation of relaxed B-factors as freshly predicted pLDDT.
4. Add recorded-output/mapping regression fixtures for those boundaries.

Then extend native confidence extraction and chain/ligand mapping in a separate slice. Only after those checks pass should the shadow assessment be connected to the orchestrator. This order avoids calibrating a policy on mislabeled structures or stale scores.

For future orchestrator edits, run the repository-required Boltz mocked tests and relevant candidate/agent/ensemble checks, then lint and formatting. Do not run API tests against a populated database. Tests of orchestration do not replace real backend-output, ligand-system construction or held-out scientific checks.

## 6. Research work deliberately deferred

- New broad epistasis sweeps solely to increase domain count; the current Study 2 question already has a result.
- A lower production K based only on repeatability, without an objective-specific non-inferiority comparison.
- A claim that ProteinMPNN selects beneficial mutations from the within-pair correlation sign test.
- QM/MM integration as a presumed rescue: the current region-selection and energy routines remain unimplemented.
- Universal weighted quality scores or acceptance thresholds without calibration.
- Running every tool for every protein, or mandatory MD solely to increase stage utilization.
- Claiming that pH/temperature context is modeled simply because it is present in the request.
- Agent benchmarking before a shared validator and strong fixed-policy baseline exist.

## 7. Source register

All repository links below are pinned to the reviewed `main` commit.

- [Merged baseline](https://github.com/Adi0521/ProPredict/commit/a9add5fac03a50121505bd538452229eeb21b949)
- [Study 1: reliability generalization](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/Process/rowC-study1-reliability-generalization.md)
- [Study 2: X-ray run](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/Process/rowC-study2-step4-xray-run.md)
- [Study 2: NMR run](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/Process/rowC-study2-step4b-nmr-run.md)
- [Study 2: aggregation and sensitivities](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/Process/rowC-study2-step5-aggregation.md)
- [Aggregation artifact](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/benchmarks/study2_aggregation_n300_k8_d5_s37-41.json)
- [Reliability artifact](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/benchmarks/score_reliability_n100_k2-4-8-16_d5_v2.json)
- [Study protocol and amendments](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/research_plan/rowC-reliability-generalization.md)
- [Current scoring](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/orchestrator/scoring.py)
- [Current orchestration](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/orchestrator/tasks.py)
- [Current agent](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/orchestrator/agent.py)
- [Boltz adapter](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/orchestrator/backends/boltz.py)
- [Historical pipeline benchmark](https://github.com/Adi0521/ProPredict/blob/a9add5fac03a50121505bd538452229eeb21b949/Process/pipeline-vs-boltz-benchmark.md)

## 8. Review verification

Branch identities and tree equality were checked directly against fetched Git references. Numeric summaries above were read from committed JSON artifacts and compared with their write-ups. This is a review of source, recorded results and selected statistical tests; it does not independently reproduce the ProteinMPNN scoring runs, co-folding, MD or experimental measurements.

Selected CPU tests: **178 passed** across `test_epistasis_stats.py`, `test_study2_aggregation.py`, `test_score_reliability.py`, `test_study2_harness.py`, and `test_study2_screen.py` in an isolated review environment. One third-party pytest deprecation warning was emitted. The environment was provisioned with the test dependencies; this is not an exact deployment-environment reproduction.

The first attempt had three failures because the review environment lacked a Parquet engine, plus a CLI regression-test failure because `PROTEINMPNN_PATH` was unset. After installing `pyarrow` and supplying a placeholder path for that argument-validation test, the same selected suite passed. No ProteinMPNN weights were used. The CLI test should set its own prerequisite environment value in a future small test-isolation fix rather than relying on a developer's `.env`.
