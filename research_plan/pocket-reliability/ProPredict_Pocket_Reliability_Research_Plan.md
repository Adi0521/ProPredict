# ProPredict: Research Plan for Protein–Ligand Pocket Reliability

**Version:** 1.0 · **Date:** November 23, 2026  
**Status:** Agreed research direction; proposed experimental protocol. No new prediction, refinement, or simulation experiments were run to produce this plan.  
**Repository reviewed:** [Adi0521/ProPredict, Epistasis-Study](https://github.com/Adi0521/ProPredict/tree/c4b8598908de41b972a2103c718df4fb45a9d1f2), commit `c4b8598908de41b972a2103c718df4fb45a9d1f2`.

## 1. Research commitment

**Given a protein sequence, a ligand, and specified environmental conditions, determine how trustworthy the predicted binding pocket and ligand pose are, identify unresolved assumptions, and test whether additional computation improves the result.**

The immediate research problem is acceptance: confident predictions currently bypass meaningful downstream assessment. The ambitious goal is to resolve the binding pocket and ligand pose under specified conditions, including pH, temperature, ionic environment, and relevant biological context.

The project will distinguish three contributions:

1. **Detection:** identify unsuitable or insufficiently supported pocket predictions, including confidently wrong ones.
2. **Improvement:** choose computations that measurably improve those predictions without unnecessarily changing reliable structures.
3. **Environmental modeling:** determine when conditions and chemical-state assumptions affect the result, and validate those effects where experimental evidence exists.

Success at detection is valuable even if reliable repair proves difficult. A negative result for refinement or an evaluator is a research outcome, provided the comparison is controlled and the limitations are explicit.

### Decisions established in the discussion

- The intended input is **protein plus ligand**, with optional environmental and biological context. Locating binding sites from a protein alone is not the initial problem.
- Pocket reliability is a central objective. Resolving the pocket under specified conditions is an ambitious reach goal, not an existing capability claim.
- A confident overall fold is insufficient for accepting a pocket-dependent result.
- Additional stages need a diagnosed reason to run and an outcome that can be measured. Stage utilization alone is not a success metric.
- Structural plausibility, coordinate accuracy, numerical repeatability, binding affinity, and mutation benefit remain separate claims.
- Existing mutation work remains a separate research track. This study does not mutate a sequence to make a structure easier to accept.
- The first comparisons should use reproducible fixed policies. An LLM agent can later be evaluated against them using the same evidence, tools, and compute limits.

### What this version locks, and what remains provisional

This document locks the scientific scope, claim boundaries, control structure, and requirement for independent evaluation. Dataset sizes, metric cutoffs, candidate evaluators, and operating targets below are explicit **working protocol choices**. Their feasibility can be revised using the pilot, with an amendment recorded before the final evaluation set is examined. They are not universal biological thresholds or already validated acceptance rules.

## 2. Why the current pipeline cannot answer the question

Source inspection at the pinned commit shows the following:

| Finding | Research consequence | Evidence |
|---|---|---|
| The initial candidate is selected by maximum mean pLDDT across backends. | Selection assumes cross-backend comparability without a demonstrated calibration. | `orchestrator/tasks.py`, initial selection |
| Standard-path acceptance uses mean pLDDT ≥75; a calculated clash penalty is omitted from the decision. | An independent warning cannot prevent acceptance. | `orchestrator/scoring.py`, `compute_post_processing` |
| Inter-model disagreement is calculated but does not gate the standard decision. | Available uncertainty information has no effect on routing. | `orchestrator/tasks.py`, ensemble comparison |
| The schema has `pae_scores`, but the Boltz adapter does not populate it; pTM and interface confidence are not carried through. | Domain and interface uncertainty cannot be assessed consistently downstream. | `models/schemas.py`; `orchestrator/backends/boltz.py` |
| Relaxation is assessed using confidence read from PDB B-factors, with stopping based on pLDDT improvement. | Altered coordinates are not independently reassessed; score provenance and scale need verification. | `orchestrator/tasks.py`, relaxation loop |
| The agent can accept without a shared enforced validator. Its return boundary copies updated coordinates into an older prediction object. | Agent and fixed paths can have different acceptance semantics; scores and provenance can become stale after refolding. | `orchestrator/agent.py`; `orchestrator/tasks.py` |
| Clash detection uses Cα atoms and residue numbers; ensemble correspondence also omits chain identity. | These helpers are inadequate for all-atom pocket checks and can mishandle homomers. | `orchestrator/scoring.py`; `orchestrator/ensemble.py` |
| MD is optional and conditional; its default production length is 0.1 ns. | Existing trajectory checks establish only limited numerical or structural sanity, not native correctness or binding stability. | `config.py`; `orchestrator/simulation.py` |

The current model-input builder passes protein sequence, copy count, and ligand SMILES to Boltz. It does not pass the supplied pH or temperature. The simulation paths use temperature and an initial protonation assignment. OpenMM uses a fixed 0.15 M ionic strength; the inspected GROMACS path adds neutralizing ions. These are not equivalent to honoring arbitrary requested ion compositions.

**Simulation-integrity prerequisite:** inspection of ligand preparation and topology loading does not establish that the intended co-folded ligand pose is correctly represented in the final simulated system. The code prepares/redocks ligands and loads or appends parameter files, but those operations alone do not prove complete coordinate/topology integration. Before using MD scientifically, verify ligand atom identity, coordinates, bonded terms, charge, receptor assembly, and environment in the actual constructed system. A redocked ligand must be treated as a new candidate, not as validation of the original pose.

### Prior results to preserve

The committed [pipeline benchmark report](https://github.com/Adi0521/ProPredict/blob/c4b8598908de41b972a2103c718df4fb45a9d1f2/Process/pipeline-vs-boltz-benchmark.md) reports 14/15 paired targets accepted initially, with the agent disabled. Pipeline performance relative to ESMFold alone was approximately −0.0056 in its reported TM metric.

For 7VDM, selection favored Boltz at pLDDT 81.47 over ESMFold at 79.41, despite reported TM values of 0.4717 and 0.7685 respectively. Separately, 7VQ6 was accepted with a reported TM value of 0.404. These illustrate two different questions: choosing the best candidate, and deciding whether any candidate is adequate.

These are historical debugging cases, not a confirmatory test set. The harness uses Kabsch alignment and positional Cα matching without full sequence alignment, so the structural measurements should be recomputed with a validated evaluator before calibrating acceptance.

The [affinity invariance report](https://github.com/Adi0521/ProPredict/blob/c4b8598908de41b972a2103c718df4fb45a9d1f2/Process/rowA-affinity-invariance-result.md) reports a pooled slope of +0.013 and a predicted-change spread 26% of the experimental spread in its MSA-off HIV-protease resistance experiment. The epistasis work separately shows why repeatable scores need not provide useful experimental ranking. Neither result should be generalized to every system, but both rule out treating a confident structural prediction as validation of biological improvement.

## 3. Define the claim being accepted

Acceptance will attach to a **specific candidate, intended use, evidence set, and modeled conditions**. Completing a job is distinct from accepting its scientific output.

| Assessment | Meaning |
|---|---|
| Fold supported; pocket unresolved | Some structural interpretation may be useful, but the pocket-dependent objective is unmet. |
| Pocket/pose supported within benchmarked scope | Available evidence satisfies a calibrated policy for the relevant task and target category. This is still a prediction. |
| Sensitive to unresolved assumptions | Plausible chemical states or preparations yield conflicting conclusions; preserve the alternatives and identify the dependency. |
| Unsupported or technically invalid | Required components are missing, preparation is invalid, or essential evidence cannot be computed. |
| Additional computation exhausted | Remaining uncertainty is reported rather than converted into acceptance. |

A result should include the pocket definition, ligand identity and stereochemistry, chemical-state assumptions, assembly, supplied conditions, conditions actually modeled, unmodeled factors, per-check findings, tool versions, structure hash, and reason for the decision.

Missing evidence is recorded as **unassessed**. It must not silently become zero clashes, low uncertainty, or a passed check.

### Initial scientific scope

- Protein sequence plus one defined, noncovalent small-molecule ligand; experimentally supported complexes form the initial accuracy benchmark.
- Start with soluble systems and biological assemblies that the chosen backends and parameterization tools can represent correctly.
- Use supplied site annotations when available, but evaluate that setting separately from sequence-plus-ligand input without a site annotation.
- Covalent ligands, unsupported metal coordination, membrane systems, unusual residues, and multiple coupled ligands are explicit extension strata. Exclusions are disclosed; no general claim covers them initially.
- Known binding in the benchmark supports pose evaluation. It does not test whether arbitrary new protein–ligand pairs bind. Nonbinder detection requires a separate dataset.
- Affinity prediction, residence time, catalytic activity, and beneficial mutation ranking are outside the initial acceptance claim.

## 4. Falsifiable hypotheses

| ID | Hypothesis | Supporting result | Outcome that limits or rejects it |
|---|---|---|---|
| H1: Acceptance | Complementary pocket/pose evidence identifies unsuitable predictions better than strong confidence-only baselines. | Lower error among accepted models at matched coverage on unseen systems. | No improvement over calibrated confidence baselines, or improvement only by accepting almost nothing. |
| H2: Selection | The evidence can choose better candidates from a fixed model pool. | Reduced selection regret and improved joint structural success at unchanged generation cost. | Comparable performance to native ranking; improvements disappear outside development families. |
| H3: Targeted computation | Diagnosed failure types predict which additional computations are useful. | Better final accuracy or lower cost than fixed and randomized routing at comparable budgets. | Improvements arise solely from more samples or refinement harms as many models as it rescues. |
| H4: Conditions | Explicitly modeling relevant chemical states and conditions improves interpretation or accuracy in systems with corresponding experimental evidence. | Better agreement with condition-matched structural or interaction observations. | Only internal trajectory differences are observed, with no independent evidence of correctness. |

H1 and H2 are the near-term research core. H3 is the improvement study. H4 is the reach study. Strong performance in one does not establish the others.

## 5. Evidence to compare

pLDDT remains a baseline and a useful feature. It is not a calibrated probability that a pocket is correct. Published monomer results can be strong [1], while model and target categories differ [2].

| Evidence family | Candidate measurements | Role and limitation |
|---|---|---|
| Native confidence | Whole-protein and pocket-local pLDDT distributions; domain PAE; available ligand/interface confidence; pTM. | Cheap baseline. Preserve predictor/version provenance. Protein–ligand confidence does not establish binding affinity. |
| Independent protein accuracy | GCPNet-EMA; DeepAccNet; QMEANDisCo as a comparator [3–5]. | Rescore coordinates and locate uncertain residues. These primarily assess protein structure and must not be assumed to judge ligand poses. |
| Protein geometry | All-atom clashes, Ramachandran and rotamer outliers, missing atoms, chain continuity; MolProbity [6]. | Detect preparation or geometric defects. Good geometry can accompany a wrong structure. |
| Packing | Local packing descriptors; abstraqt as an exploratory evaluator [7]. | Complement confidence where geometry appears implausible. Transfer beyond its published setting must be tested. |
| Ligand validity | Molecular identity, stereochemistry, internal geometry, strain-related flags, and clashes with receptor/cofactors; PoseBusters [8]. | Directly relevant to ligand poses. Passing does not identify the correct binding mode. |
| Candidate agreement | Ligand-pose clustering, local contact agreement, side-chain alternatives, domain-aware alignment, seed/backend diversity. | Detect unresolved alternatives. Agreement between correlated models is not independent verification. GATE motivates combining single-model and ensemble evidence [9]. |
| Assembly interfaces | Interface PAE and native interface confidence; pDockQ2 or ipSAE where appropriate [11–12]. | These methods concern protein–protein interfaces. Do not reuse their thresholds as validated protein–small-molecule criteria. |
| Conditional behavior | Sensitivity to plausible protonation/tautomer states and selected preparation assumptions; replicated MD observables. | Can reveal assumption dependence. Sensitivity alone cannot distinguish real biology from model error. |

Choose one main independent protein evaluator after the pilot rather than accumulating every method. EQAFold and CONFIDE are exploratory alternatives requiring different model access or stronger transfer validation [17–18].

The initial acceptance policy should be interpretable: task-completeness checks, explicit invalidity flags, and a small calibrated quality model or rule set. Retain the component measurements. A single unexplained weighted sum is not the scientific endpoint.

## 6. Datasets and separation of evidence

### Sources

Use a versioned protein–ligand resource such as PLINDER for curation, linked apo/holo systems, and similarity-aware splitting [23]. PoseBusters supplies useful geometric validity tests and historical benchmark complexes [8]. FoldBench supplies an additional co-folding evaluation source and novelty strata [24]. Pin exact releases; neither a benchmark's name nor an old publication cutoff establishes that a newer model has never seen its targets.

A retrospective dataset can assess the new decision policy even if some underlying predictors saw related data, but that claim must be separated from generalization of the predictors themselves. Record known training cutoffs and protein, pocket, and ligand similarities; mark unavailable training provenance as unknown.

### Proposed scale

| Set | Working size | Purpose |
|---|---:|---|
| Pilot | 20 complexes | Verify inputs, evaluator behavior, labeling, runtime, and failure capture. Never included in final performance claims. |
| Development | 60 complexes | Choose features, a main evaluator, and policy form. Use grouped internal validation. |
| Calibration | 60 complexes | Set the operating threshold for the already chosen policy. |
| Locked evaluation | 120 complexes | One final comparison of frozen policies and prespecified analyses. |

These are feasibility targets, not a power calculation. Reduce complexity before reducing independence. If resources only support a smaller panel, label it a pilot and do not claim a precise acceptance-risk bound.

Use one primary representative per family cluster where practical. Keep all seeds, preparations, chemical states, apo/holo pairs, and closely related systems together. Use protein/pocket clustering and ligand similarity checks to prevent easy overlap across partitions. Report protein novelty and ligand novelty separately; a strict jointly novel subset may be smaller. Log split algorithms, cutoffs, random seeds, and any dropped clusters before examining evaluation outcomes.

### Reference quality and allowed inputs

- Curate ligand identity, occupancy, alternate conformations, pocket completeness, construct boundaries, mutations, and biological assembly before model comparison. Proposed initial X-ray resolution cap: 2.5 Å, subject to pilot feasibility and local-quality review. Resolution alone is insufficient.
- Separate targets with ambiguous ligand density or missing pocket residues from the primary coordinate-accuracy endpoint. Publish their exclusion reasons and assess them as an uncertainty challenge where useful.
- Main inference receives sequence, ligand chemistry, and independently available context. Reference coordinates, native contacts, and the true pocket location remain in the evaluation process.
- A native ligand-defined docking box is privileged information. If used, label that arm explicitly and compare it only with similarly informed methods.
- Experimental-receptor redocking is an upper-bound diagnostic or component check, not an end-to-end competitor to sequence-plus-ligand prediction.
- Crystallization pH, cryogenic collection temperature, and biochemical assay conditions are different metadata. Missing values stay missing; they are not silently replaced by physiological defaults.
- Use naturally generated candidate pools for primary calibration. Artificial clashes, pose displacements, and intentionally wrong assemblies are separate stress tests and do not define the main failure prevalence.

## 7. Outcomes and acceptance metrics

### Keep deployment measurements separate from reference-based evaluation

| Available at deployment | Used offline against an experimental reference |
|---|---|
| Native confidence; independent estimated accuracy; geometry; packing; pose agreement; chemical-state sensitivity. | Sequence/chain-aware structural alignment; pocket RMSD or lDDT; ligand RMSD; reference contact recovery; side-chain errors. |

Pocket features at deployment use supplied site annotations or the predicted ligand neighborhood, with explicit labels for the two settings. A wrong ligand location can produce a plausible but irrelevant neighborhood; local protein quality alone cannot detect that reliably. Use alternative poses and ligand-specific evidence, and evaluate site localization errors explicitly.

For offline scoring, define the reference pocket as residues with a heavy atom within 6 Å of a reference ligand heavy atom. Use validated sequence and chain correspondence. Align the binding domain/receptor backbone according to a fixed protocol, then compute symmetry-aware ligand heavy-atom RMSD **without independently aligning the ligand**. Report whole-receptor alignment as a sensitivity analysis for multi-domain targets. Handle ligand atom symmetry and equivalent biological assemblies explicitly.

### Working benchmark label

The initial **joint structural success** label requires:

1. Correct ligand chemistry, intended assembly, and complete evaluable candidate.
2. Ligand heavy-atom RMSD ≤2 Å after the fixed receptor alignment.
3. Passing the prespecified applicable PoseBusters validity checks.
4. Reference-pocket backbone RMSD ≤1.5 Å using the defined pocket and mapping.

The 2 Å ligand criterion follows a common docking benchmark convention [8]. The pocket cutoff is a proposed study choice. Freeze these definitions after the pilot and before development comparisons. Report each component and the continuous errors alongside the joint label; do not hide failures inside a binary aggregate.

Pocket side-chain geometry, residue/ligand contact recovery, and protein–ligand distance errors are key secondary outcomes. Report side-chain symmetries and ambiguous experimental conformers correctly. The joint label alone does not certify catalytic geometry, water networks, the binding free energy, or behavior at a new pH. A claim of improved pocket resolution must include evidence from the pocket-specific outcomes.

### Primary policy outcomes

- **Acceptance risk:** fraction of accepted, evaluable predictions that fail the joint structural label. This is not the conventional false-positive rate over all negatives.
- **Coverage:** fraction of all attempted eligible systems receiving an accepted final result. Missing components and tool failures cannot disappear from this denominator.
- **Selection regret:** gap between the selected candidate's reference quality and the best candidate in the same pool. The reference-based best candidate is an offline diagnostic only.
- **Improvement and harm:** paired changes in ligand/pocket accuracy, successful rescues, and degradation of initially successful structures.
- **Cost:** total GPU/CPU time, wall time, peak memory, attempts, failures, and tool calls. Report optional dollar estimates with the rate and date.

Working operating target: **acceptance risk ≤10% with at least 30% coverage** on the defined population. This is a research target, not a deployment guarantee. Compare full risk–coverage curves and fixed coverage points (30%, 50%, and 70%) so a policy cannot appear superior merely by abstaining more.

Do not claim the risk target is established unless the prespecified one-sided 95% upper uncertainty bound is also ≤10%. Even with zero observed failures, 29 independent accepted systems are needed for an exact binomial upper bound below 10%; related targets require cluster-aware treatment and may provide less evidence. Do not extend the test set after looking at results until a bound happens to pass. Any extension is a separately registered replication.

## 8. Study A: Can we select and accept better predictions?

**Candidate pool:** start with four Boltz samples per system under one pinned model build, MSA setting, and inference configuration. Fix the seed schedule. Save every candidate and native confidence output. Broader backend diversity is a later ablation after the single-backend comparison is interpretable.

ESMFold can supply a protein scaffold or fold comparator. Its protein-only output is not an eligible final protein–ligand candidate until a separately logged ligand-modeling step produces the complete requested system.

| Arm | Selection and assessment | What it tests |
|---|---|---|
| A0: Historical rule | Mean-pLDDT selection and threshold 75, with task-completeness failures reported. | Documents the existing behavior; not the only comparator. |
| A1: Native ranking | Boltz native ranking/confidence, with calibration on the same target population. | Strong model-specific baseline. |
| A2: Confidence features | Local pLDDT plus available global/interface confidence and completeness. | Benefit of using already available outputs correctly. |
| A3: Geometry/chemistry | A2 plus all-atom and ligand validity checks. | Incremental value of inexpensive independent checks. |
| A4: Independent accuracy | A3 plus the chosen protein-accuracy estimator and prespecified pocket aggregation. | Incremental value of independent coordinate assessment. |
| A5: Ensemble evidence | A4 plus pose/contact disagreement and domain-aware agreement. | Incremental value of alternative predictions. |

Choose the final feature set and model form on development data. Apply calibration separately to each comparator. Evaluate selection and acceptance independently, because a method can rank a pool well while being unable to identify when every candidate is poor.

Mandatory ablations: remove independent accuracy, remove geometry/chemistry, remove ensemble features, replace local confidence with the global mean, and separate selection changes from acceptance changes. Report family-level performance and confidently wrong cases.

**Advance condition:** an added component shows held-out benefit over the strongest applicable baseline, or exposes a clearly characterized failure class worth a dedicated study. Otherwise retain the simpler baseline and publish the negative result.

## 9. Study B: Does targeted additional computation help?

Run only after candidate provenance, system construction, and evaluation are trustworthy. Detection scores are not automatically action-value estimates; establish which actions help which failure classes empirically.

| Diagnostic finding | Candidate action | Required evidence of benefit |
|---|---|---|
| Local geometric defects with otherwise consistent structure | Restrained minimization or relaxation. | Defects improve without worsening reference pocket or ligand accuracy. |
| Several plausible but conflicting poses | Additional co-folding samples or an explicitly separate docking arm. | Better selected pose and lower selection regret at matched cost. |
| Uncertain side chains or pocket backbone | Targeted side-chain sampling or constrained local refinement. | Pocket-specific accuracy improves; reliable surrounding regions are preserved. |
| Missing partner/cofactor or incorrect assembly | Rebuild the correct system when justified by independent biological information. | Required components and mapping are correct; compare like-for-like inputs. |
| Unresolved protonation or ligand tautomer choice | Enumerate justified chemical states; optionally run replicated MD. | Identify sensitivity; claim improved correctness only with external evidence. |
| Low-confidence region consistent with disorder | Preserve uncertainty or restrict the claim. | Avoid artificial rigidification merely to raise a score. |

Compare the chosen policy with: no extra action; more sampling only; a fixed refinement protocol; and randomized routing over the same **eligible** actions. An offline best-action oracle measures remaining headroom but is never an operational policy.

Use both a fixed extra-prediction budget and measured compute comparisons. Equal call counts alone do not equate Rosetta, docking, and MD costs. Cost accounting includes the assessor and failed attempts. Run each arm from identical initial candidates; avoid cached outputs leaking across arms.

For MD, begin with preparation/minimization and short trajectories as feasibility diagnostics. A proposed scientific pilot uses three independent velocity seeds and up to 10 ns per replicate on a small prespecified subset, subject to measured cost. This duration is not presumed sufficient for equilibration, pose discrimination, or binding/unbinding. Evaluate convergence and uncertainty before escalating length. Preserve the initial structure as a candidate.

Define how a trajectory yields a representative model using only simulation-side information, such as a prespecified clustering rule. Never choose the frame nearest the experimental structure. Record restrained and unrestrained analyses separately; a restraint-induced low RMSD is not evidence of natural stability.

DeepAccNet provides a precedent for accuracy-guided refinement [4]. MD studies also show that refinement can degrade accurate AF2 models [13]; ReFOLD illustrates efforts to preserve reliable regions [14]. These motivate testing selective interventions rather than assuming universal gains.

**Advance condition:** a frozen routing policy improves held-out outcomes or achieves comparable outcomes at lower total compute. If additional sampling explains all gains, narrow the contribution accordingly. If no method repairs errors reliably, retain detection and abstention as the demonstrated contribution.

## 10. Study C: Pocket reliability under specified conditions

This is the reach study. Begin with a small number of well-characterized systems with relevant measurements; do not treat a large unlabeled pH/temperature sweep as validation.

### pH and chemical states

Compare the existing fixed protonation preparation with a justified set of protein and ligand protonation/tautomer alternatives. Consider nearby titratable residues, ligand formal charge, and pKa uncertainty. A supplied pH does not uniquely determine every microscopic state, particularly in a binding site.

Do not assign equal thermodynamic probabilities to enumerated states or average affinities without a valid weighting model. Initially report state-specific predictions and sensitivity. Constant-pH MD is a later option where ligand parameters, sampling, and the chosen implementation support it [20–22].

The BACE1/BACE2 inhibitor study provides a concrete motivating example in which ligand protonation affects hydration and binding interactions [20]. It is a candidate case study, not an untouched evaluation target once used for method development. Other systems must be chosen for available condition-specific evidence before observing model outcomes.

### Temperature and environment

- Set and record the actual thermostat temperature, solvent, ionic composition, pressure protocol, and relevant partners.
- Preserve the distinction between a diffusion sampling parameter and physical temperature.
- Use conditions supported by the system's experiments. Matching a thermostat alone does not establish accurate temperature-dependent conformational populations.
- Honor requested salt composition where implemented; otherwise mark it unmodeled. Neutralization and a specified salt concentration are distinct operations.
- Add membrane or metal/cofactor cases only once system construction and parameterization are validated for that class.

### Controls and interpretation

Compare unconditioned co-folding, fixed preparation, and explicit alternative-state/condition modeling using the same underlying complexes. Use repeated runs at unchanged conditions as a noise control. Include well-supported insensitive systems where suitable data exist, so the method is not rewarded for predicting a change everywhere.

Primary evidence should concern pocket/pose geometry or interactions under matched conditions. Binding assays can support condition-dependent behavior, but affinity changes alone do not prove a particular geometry. Do not interchange Kd, Ki, IC50, or assay temperatures without an explicit justified model.

If no condition-matched structural or interaction evidence exists, the outcome is **sensitivity to assumptions**, not proof of the correct conditional structure. Real biological sensitivity is not automatically a reason to reject a model; unresolved uncertainty about that sensitivity is a reason to qualify the claim.

## 11. Statistical and provenance rules

- The independent unit is the biological system or family cluster, not a residue, seed, trajectory frame, or mutation derived from the same system.
- Use paired differences and cluster-level resampling for policy comparisons. Report uncertainty, per-system results, and the number of independent clusters.
- Specify one primary method/comparator contrast on development data; treat the remaining method comparisons as secondary or adjust for multiplicity.
- Choose the policy before calibration, and the threshold before final evaluation. The final set is not a source of new heuristics.
- Report all attempted targets, missing predictions, invalid assemblies, missing metrics, and technical failures. Accuracy among successful runs is secondary to end-to-end reporting.
- Store initial and transformed structures separately. Every metric records the exact coordinate hash and chemical system it evaluated.
- Recompute coordinate-dependent metrics after changes. Original pLDDT/PAE remain provenance unless legitimately regenerated; they do not become fresh scores for a modified structure.
- Keep normalization explicit (0–1 versus 0–100; Å versus nm; °C versus K; concentration units). Validate score parsing before calibrating thresholds.
- Keep scoring/evaluation code versioned independently of the policy. Evaluate chain and ligand correspondence on known examples before using it for conclusions.
- Do not silently change the sequence, ligand, stereochemistry, assembly, or modeled conditions during repair. Any justified change creates a new labeled candidate.
- A later agent must use the same final validator and hard resource ceilings as deterministic policies. Mutation search remains read-only unless an explicit mutation action is authorized in that separate task.

## 12. Milestones, deliverables, and stopping rules

The order is driven by evidence, not a promised calendar. Runtime and monetary estimates will be based on the pilot; this plan does not authorize launching paid experiments.

| Milestone | Deliverable | Exit criterion |
|---|---|---|
| M0: Measurement and system integrity | Versioned output/provenance audit; evaluator checks; protein–ligand simulation smoke cases. | Correct ligand and assembly, trustworthy mapping and score scales, explicit handling of failed checks. No MD scientific claims before this passes. |
| M1: Pilot and protocol freeze | Twenty-system feasibility report; final eligibility rules; frozen metrics/splits; amended resource estimates. | Inputs and labels are evaluable; proposed scale is feasible; no final-test outcome inspection. |
| M2: Acceptance and selection | Shared candidate bank; baseline comparisons; calibrated policies; risk–coverage and regret analyses. | H1/H2 supported, narrowed, or rejected with held-out evidence. |
| M3: Targeted computation | Paired action results, harm/rescue analysis, cost–accuracy comparison. | H3 supported or a documented reason to retain detection-only behavior. |
| M4: Conditional case studies | Matched-condition evidence, chemical-state alternatives, replicated uncertainty analysis. | H4 supported for named systems, or reported only as sensitivity. |
| M5: Research release | Reproducible report, versioned manifests, limitations, and final claim statement. | Every claim is tied to its tested population, evidence, and failure cases. |

Freeze a per-target budget for candidate generation and each optional action after measuring the pilot. Include retry limits and a ceiling on total extra compute. Stop an individual run when the ceiling is reached and return unresolved. Stop an action family if technical integrity cannot be established or if development evidence consistently shows harm; record the decision before final evaluation.

### Required artifacts

- `study_protocol.md`: locked questions, primary contrasts, metrics, and dated amendments.
- `dataset_manifest`: source release, identifiers, construct/assembly/ligand mapping, conditions, eligibility, novelty annotations, and partition.
- `candidate_manifest`: model/build, seed, MSA configuration, chemical state, coordinate hash, native scores, and failure status.
- `assessment_table`: component measurements, missing-evidence flags, policy decisions, and metric provenance.
- `action_results`: starting/ending candidate hashes, action settings, resource use, outcome measures, and failures.
- `evaluation_report`: risk–coverage curves, calibration, selection regret, pocket/pose accuracy, harm/rescue, subgroup results, and compute costs.
- `condition_case_studies`: supplied versus modeled conditions, experimental metadata, assumptions, and the limits of each conclusion.

## 13. Practical starting point

The next work is M0: establish that a complete protein–ligand candidate can be assessed correctly, that confidence stays attached to the correct coordinates, and that a prepared simulation actually contains the intended system. In parallel, curate the pilot and select one independent protein evaluator plus ligand-specific validity checks.

The first research result should answer: **Which confidently accepted predictions are unsuitable for pocket-dependent use, and which observable signals detect them?** Only after that is measured should additional computation be evaluated as a remedy.

## 14. Reading and method-selection register

The papers below motivate candidate methods and controls; they do not establish that those methods work on ProPredict. Prioritize [1], [3], [4], [8], [10], [13], and [23] for the initial study. Some sources were accessible through primary abstracts or indexed article text rather than unrestricted full text; implementation-specific decisions require reading the relevant methods and software documentation before protocol freeze.

| Ref. | Paper / resource | Relevance |
|---|---|---|
| [1] | Edmunds et al. (2024), [Benchmarking of AlphaFold2 accuracy self-estimates](https://doi.org/10.1093/bioinformatics/btae491) | Strong confidence-only controls; monomer versus assembly differences. |
| [2] | Mahtha et al. (2026), [Comparative evaluation of AlphaFold and ESMFold](https://doi.org/10.1093/nargab/lqag002) | Confident errors and differences across predictor/target classes. |
| [3] | Morehead et al. (2024), [Protein structure accuracy estimation using geometry-complete perceptron networks](https://doi.org/10.1002/pro.4932) | Candidate independent local protein-accuracy estimator, GCPNet-EMA. |
| [4] | Hiranuma et al. (2021), [Improved protein structure refinement guided by deep learning based accuracy estimation](https://doi.org/10.1038/s41467-021-21511-x) | DeepAccNet and an explicit connection between estimated errors and refinement. |
| [5] | Studer et al. (2020), [QMEANDisCo—distance constraints applied on model quality estimation](https://doi.org/10.1093/bioinformatics/btz828) | Local quality assessment incorporating homolog-derived distance evidence. |
| [6] | Williams et al. (2018), [MolProbity: More and better reference data for improved all-atom structure validation](https://doi.org/10.1002/pro.3330) | Protein geometry and all-atom validation. |
| [7] | [Fold or flop: quality assessment of AlphaFold predictions on whole proteomes](https://doi.org/10.1093/bioadv/vbag190) (2026) | Packing-based assessment and abstraqt as an exploratory complement. |
| [8] | Buttenschoen et al. (2024), [PoseBusters](https://doi.org/10.1039/D3SC04185A) | Distinguishes pose accuracy from chemical and physical validity. Historical docking comparisons should not be read as current universal rankings. |
| [9] | [Estimating protein complex model accuracy using graph transformers and pairwise similarity graphs](https://doi.org/10.1093/bioadv/vbaf180) (2025) | GATE; combining individual-model features and candidate similarity. |
| [10] | Fadini et al. (online 2025; issue 2026), [Model Quality Assessment for CASP16](https://doi.org/10.1002/prot.70037) | Separate evaluation of accuracy, interfaces, and selection. |
| [11] | Zhu et al. (2023), [Evaluation of AlphaFold-Multimer prediction on multi-chain protein complexes](https://doi.org/10.1093/bioinformatics/btad424) | pDockQ2 for protein–protein interfaces; scope limits matter. |
| [12] | Dunbrack (2025), [Rēs ipSAE loquunt: What's wrong with AlphaFold's ipTM score and how to fix it](https://doi.org/10.1101/2025.02.10.637595), preprint version consulted | Interface-specific PAE-based scoring and effects of unrelated regions. |
| [13] | Heo, Janson and Feig (2021), [Physics-based protein structure refinement in the era of artificial intelligence](https://doi.org/10.1002/prot.26161) | Evidence that MD refinement can harm already accurate AF2 predictions. |
| [14] | [Improvement of protein tertiary and quaternary structure predictions using ReFOLD and AlphaFold2 recycling](https://doi.org/10.1093/bioadv/vbad078) (2023) | Refinement that aims to preserve reliable regions. |
| [15] | [Predicting multiple conformations via sequence clustering and AlphaFold2](https://pubmed.ncbi.nlm.nih.gov/37956700/) (2023) | AF-Cluster; motivation for retaining alternative conformations. |
| [16] | [AlphaFold predictions of fold-switched conformations are driven by structure memorization](https://doi.org/10.1038/s41467-024-51801-z) (2024) | Limits of confidence-based alternative-state selection and generalization. |
| [17] | Verburgt et al. (2025), [AlphaFold model quality self-assessment improvement via deep graph learning](https://doi.org/10.1002/pro.70274) | EQAFold; confidence-head improvement, with integration requirements beyond a generic structure checker. |
| [18] | Gao et al. (2025), [CONFIDE](https://arxiv.org/abs/2512.02033), preprint version consulted | Diffusion-embedding assessment; exploratory, requiring internal model access. |
| [19] | [Investigating whether deep learning models for co-folding learn the physics of protein-ligand interactions](https://doi.org/10.1038/s41467-025-63947-5) (2025) | Perturbation challenges and the limits of inferring physical response from a plausible pose. |
| [20] | Henderson et al. (2018), [How Ligand Protonation State Controls Water in Protein-Ligand Binding](https://doi.org/10.1021/acs.jpclett.8b02440) | Concrete BACE case study connecting protonation, hydration, and binding interactions. |
| [21] | [Toward Accurate pH-Dependent Binding Constant Predictions Using Molecular Docking and Constant-pH MD Calculations](https://doi.org/10.1021/acs.jctc.4c01291) (2025) | Condition-aware modeling and comparison with experimental binding measurements. |
| [22] | [Force Field Limitations of All-Atom Continuous Constant pH Molecular Dynamics](https://doi.org/10.1021/acs.jpcb.4c05971) (2024) | Force-field and solvent dependence of protonation modeling. |
| [23] | [PLINDER: The protein-ligand interactions dataset and evaluation resource](https://doi.org/10.1101/2024.07.17.603955), preprint; [current software and dataset documentation](https://github.com/plinder-org/plinder) | Curation, apo/holo relationships, and protein/pocket/ligand similarity-aware splitting. Pin a specific release. |
| [24] | [Benchmarking all-atom biomolecular structure prediction with FoldBench](https://doi.org/10.1038/s41467-025-67127-3) (2025) | Co-folding benchmark source; novelty definitions must be checked against the exact deployed model. |

## 15. Amendment log

| Version | Date | Change | Evidence status |
|---|---|---|---|
| 1.0 | 2026-11-23 | Established protein–ligand pocket reliability as the central research objective and modeling under specified conditions as the reach objective. Defined separate detection, improvement, and environmental studies. | Based on conversation, source inspection, historical committed results, and literature research. New experiments pending. |

Future amendments must state the reason, affected endpoint or resource assumption, and whether any development, calibration, or final-evaluation outcomes had been inspected when the change was made.
