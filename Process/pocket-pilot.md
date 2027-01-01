# Pilot feasibility · Issue #13

December 28, 2026 · [Issue #13](https://github.com/Adi0521/ProPredict/issues/13) ·
[Study audit](../research_plan/pocket-reliability/ProPredict_Branch_and_Study_Audit.md)

## Step 1 · Reconcile producer output

The [integration test](../tests/test_capture_replay.py) runs the merged
prediction core against the two [shared fixtures](../tests/fixtures/candidate_contract/README.md).
It replaces external compute with synthetic or previously recorded outputs.
The real recorder writes a fresh manifest, contract and artifact files for
each case. The [offline reader](../benchmarks/offline_reader.py) verifies
these files before joining independent reference rows.

Each comparison must use the same capture. Running the producer again
assigns fresh IDs, even if it returns identical bytes. The
[reconciliation check](../benchmarks/pilot_replay.py) compares run and system
identity, attempts including failures, candidate ownership, output ranks,
structure and confidence evidence, and the eligible set. Ordering and
reference labels can change. Repeated digests retain distinct candidate IDs.

These checks establish whether comparisons use the same recorded outputs.
They provide no estimate of accuracy on independent systems.

The two fresh captures each retained three calls, one failure, two distinct
outputs and one eligible candidate. Both label comparisons reconciled.
The replay and integration suites passed 25 tests, including omitted
ineligible rows, dropped failures, altered evidence and repeated file bytes.

## Step 2 · Count attempted systems and report gaps

The [feasibility summary](../benchmarks/pilot_feasibility.py) takes a
validated [pilot manifest](../benchmarks/pilot_manifest_v1.json) and a launch
ledger. Each ledger key is an eligible pilot system ID. Its value is a tuple
of offline evaluations, one per distinct capture. Use an empty tuple when a
launch has no readable capture. Start the ledger from launch records, since
scanning only successful directories would lose those failures. A missing
key means the system has yet to be attempted.

The denominator counts every attempted eligible system once. A system can
have several draws, a draw can involve a retry and an invocation can return
several outputs. The report keeps planned draws, observed invocations and
output counts separate. A missing label, ambiguous mapping or failed call
never removes the system. Review the per-system rows alongside the totals.
Reason counts can overlap on one output.

### Local replay observations

The two cases below are software checks using the Step 1 captures. The
counts come from each original capture once, before adding the test labels.
Each call's recorded wall time includes local adapter work. The external
model and CLI were replaced with stored outputs. These timings cannot
predict GPU scheduling, inference time or pilot expense.

| Fixture | Calls | Failed / partial | Outputs | Missing requested component | Missing labels | Ambiguous mappings | Sum of call times |
|---|---:|---:|---:|---:|---:|---:|---:|
| Synthetic | 3 | 1 / 0 | 2 | 1 | 2 | 0 | 8.15 ms |
| Recorded | 3 | 1 / 0 | 2 | 1 | 2 | 0 | 12.24 ms |

The synthetic failure was a simulated timeout. The recorded case repeated a
preflight rejection. All six invocations lacked GPU time and dollar cost.
Their totals remain unknown. The local replay exposed no missing referenced
files. Both cases stayed unresolved without offline labels. Neither fixture
counts toward the 20-system pilot.

The report uses `known_sum` for measured values. Each missing measurement
or entirely missing capture increments `unknown_count` and makes `total`
null. Use distinct run IDs per system. Repeating a run or reusing an
attempt ID would charge twice, so the summary rejects that ledger.
For a system with some readable runs, include `None` for each known
missing capture. For example, `(evaluation, None)` records two launches,
one readable capture and one gap. The known measurements remain available,
the total stays unknown and the system counts once.

Use one comparison's verified data for each launched run after reconciliation.
The following example checks the draft without starting any jobs.

```python
from pathlib import Path
from benchmarks.pilot_feasibility import summarize_pilot
from benchmarks.pilot_manifest import PilotManifest

plan = PilotManifest.model_validate_json(Path("benchmarks/pilot_manifest_v1.json").read_bytes())
report = summarize_pilot(plan, attempted={})
print(report["overall"]["enrolled_system_count"], report["overall"]["attempted_system_count"])
```

## Step 3 · Pre-holdout protocol decision

**Use the pilot for feasibility only. Use the proposed locked evaluation
for estimation only.** The [draft manifest](../benchmarks/pilot_manifest_v1.json)
currently has zero real systems enrolled. No real draws were launched and
no holdout data was accessed during this review.

| Partition | Proposed systems | Permitted use |
|---|---:|---|
| Pilot | 20 | Check completeness, mapping, replay and cost reporting before freezing the protocol. Exclude the pilot from performance estimates. |
| Development | 60 | Choose features and the model. |
| Calibration | 60 | Set the operating threshold for the chosen model. |
| Locked evaluation | 120 | Estimate outcomes and uncertainty once under the frozen protocol. |

Four planned draws per pilot system give 80 planned draws and at most 20
independent systems. Assign protein family, pocket, ligand series and
related-system IDs across all sources before splitting. Two systems linked
through any of these fields stay together, including links through excluded
systems. The report counts connected groups among enrolled and attempted
systems separately. These counts depend on the supplied links. They do not
prove independence.

### Why the provisional evaluation supports estimation

Use all attempted eligible systems as the denominator N. With A accepted,
F known accepted failures and U unresolved accepted outcomes, report
coverage A/N and the risk interval F/A to (F+U)/A. Use F+U for a conservative
upper bound. An accepted result missing a required component counts as a
known failure. When N is zero, coverage is undefined. When N is positive
and A is zero, coverage is zero and acceptance risk is undefined.

At exactly 30% coverage of 120 systems, there would be 36 accepts. For a
fixed rule and independent accepts, the one-sided exact 95% binomial upper
risk bound is 7.98% for zero failures and 12.51% for one. A single failure
crosses the proposed 10% target. These are design illustrations from the
[study audit](../research_plan/pocket-reliability/ProPredict_Branch_and_Study_Audit.md).
A confirmatory claim would require prospective sizing for power, expected
failure rate, coverage and independent group count. Specify the analysis
for related systems before opening the holdout. Do not expand the locked
sample in response to observed results.

### Amendment log · December 28, 2026

| Decision | Reason |
|---|---|
| Separate feasibility from the later evaluation | The two fixture replays verify the software path. They leave real mapping quality, runtime and cost unanswered. |
| Compare each captured bank without regenerating outputs | Fresh IDs and different eligible sets could change the question being compared. |
| Use the launch ledger for the denominator and retain missing captures | A directory scan alone would omit failed launches. |
| Keep the provisional 60/60/120 design for estimation | Precision at the target coverage depends strongly on the number of independent accepts. |

**Readiness decision.** Software replay passed on both fixtures. Protocol
freeze remains pending real pilot evidence. Before freezing, review every
missing capture, unresolved mapping and technical failure, reconcile
resource coverage and record any further amendments with dates and reasons.

### Local verification

```sh
python -m pytest -q tests/test_pilot_replay.py tests/test_pilot_feasibility.py tests/test_capture_replay.py
```

All 36 focused tests passed. The broader offline suite passed 321 tests
with three integration tests deselected. The separate Boltz run passed 24
tests with two skips. Ruff lint and formatting checks passed. The draft
example printed `0 0` for enrolled and attempted systems.

## Offline evaluator follow-up

[Offline pocket scoring](pocket-scoring.md) documents the provisional
single-chain evaluator, its static controls and the reference curation
blocker. The pilot roster stays empty until independent review.

## Proposed eligibility review

The [tiered reference review](pocket-review-policy.md) identifies four
records for primary review in the existing queue. All four have shorter
declared sequences than the queue median. No eligibility version or pilot
assignment has changed.

## December 30, 2026 · Source selection accepted

Review PLINDER 2026-09 first and use FoldBench for secondary comparison.
The [source comparison](pocket-source-report.md) found broader coverage of
longer proteins in PLINDER. Verify each reference against its versioned PDB
deposit. Keep the historical PoseBusters archive and final benchmark distinct.

This decision sets the order of source review. The tiered eligibility policy
remains a draft, the roster is empty and prediction generation stays on hold.
No endpoint, compute budget or split changed. No development, calibration or
locked outcomes informed the decision.

## December 31, 2026 · Grouping and feasibility decision

[Separate overlap reports](pocket-dimensions.md) show substantial protein
and ligand diversity within the largest joint component. Keep joint
components together across partitions. Use the new [offline split check](pocket-dimensions.md#step-3--check-proposed-assignments-against-the-entire-graph)
on the combined proposed manifest to catch omitted bridges. Report novelty
only relative to a named comparison set. Training overlap remains unknown.

The current 613 primary reviews cannot supply the proposed 60/60/120
partitions under this rule. Only 27 lie outside the 586-member component.
[Review those cases first](pocket-dimensions-outside.csv) to preserve
options for the pilot. This is a feasibility finding. No enrollment,
threshold adjustment, split assignment or compute launch was made.
