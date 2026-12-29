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
