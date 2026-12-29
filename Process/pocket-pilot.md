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
An empty tuple indicates a system without any readable captures. If one
of several draws is lost, record that gap in the launch log separately.
The contract alone cannot reconstruct the missing invocation.

The pilot, replay and offline-reader suites passed 84 tests. Coverage
includes repeated runs, unmeasured costs, cache hits, partial calls,
excluded systems that link two groups, and missing captures.
