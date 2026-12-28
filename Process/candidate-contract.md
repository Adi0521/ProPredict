# Candidate contract v1.0.0

**December 28, 2026 · PR 1 review · Contract and replay checks**

The [study audit](../research_plan/pocket-reliability/ProPredict_Branch_and_Study_Audit.md)
requires runtime capture and offline evaluation to agree on what happened in a run.
One invocation can fail without producing an output or produce several outputs.
Several policies can review the same outputs. Counting any of these records as
interchangeable would lose failures or count the same work more than once.

## What changed

[CandidateContract](../models/candidate_contract.py) represents one run for one
system. It requires an explicit schema version of `1.0.0`. Read a saved snapshot
with `CandidateContract.model_validate_json` and write it with `model_dump_json`.
Records are frozen, collections serialize as arrays, and unknown fields are rejected.

| Record | What it preserves | Validation |
|---|---|---|
| Attempt | Invocation ID, backend, configuration fingerprint, seed, cache source, status, timing and cost | Partial and failed calls require a reason. Successful calls require at least one output. Unmeasured costs remain null. |
| Candidate | Output ID, producing attempt, optional parent, declared identities, rank, structure digest and evidence references | Parent links resolve without cycles. Ranks are unique within an attempt when supplied. Distinct outputs can share the same digest. |
| Decision | Policy identity, considered and selected IDs, findings, skipped stages, outcome and shadow mode | Selection is optional unless the outcome is supported. A selected ID must be among those considered. |

The contract validates run and system membership and checks record references.
The structure hash covers the exact stored bytes. Loading metadata compares the
declared digests. A reader must call `ArtifactReference.verify_bytes` on the actual
bytes to detect file changes. The model does not fetch artifact URIs.

## Audit findings

| Requirement | Evidence | Status |
|---|---|---|
| Versioned records and integrity checks | [Contract tests](../tests/test_candidate_contract.py) cover round trips, failures, invalid references, lineage and multiple ranks. | Passed |
| Three attempts, one match, then zero when the complete output is removed | [Synthetic replay](../tests/fixtures/candidate_contract/README.md) retains the timeout. The incomplete output scores 0.94 and the matching output scores 0.72. The reader verifies both scores and file hashes. | Passed on synthetic data |
| Shared recorded backend fixtures | [Native replay](../tests/test_candidate_contract_recorded.py) verifies one cached ESMFold PDB, one failed call and five matched Boltz files. Only the complex matches. Removing it leaves zero eligible outputs. | Passed for native file replay |
| Offline labels stay outside runtime decisions | [Reference isolation tests](../tests/test_candidate_contract_reference.py) run the fixed orchestrator twice with identical mocked producers and cache misses. Flipping one offline label changes the joined label while the selected ID, returned output and post-processing remain identical. | Passed for current fixed runtime |
| Existing API compatibility | [HTTP tests](../tests/test_candidate_contract_api.py) use SQLite in memory and mocked Celery and Modal calls. They cover submission, status, legacy results, saved JSON and both download endpoints. | Passed in isolation |

**Retained outputs.** `matching_candidates` returns all declared identity matches
for audit. `eligible_candidates` restricts these to successful attempts. Failed
and partial outputs can appear in findings and considered IDs, but selecting one
invalidates the contract. A successful retry can share the same file digest.
Eligibility here covers execution status and identity only. Artifact verification
and scientific assessment remain separate. The synthetic fixture's decision is unresolved.

**Recorded replay.** The [reader](../benchmarks/candidate_replay.py) checks the
bytes of every referenced artifact. The [fixture notes](../tests/fixtures/candidate_contract/README.md)
describe the three separate events grouped under one replay ID. The failed
call was an intentional input-validation failure. The single GPU call took
46.9 seconds inside the backend and produced a CIF, a JSON summary and three
NPZ files. The 36 pLDDT tokens match the CIF values after unit conversion.
The protein-only Cα mean was 76.64 points. The recorded complex-wide pLDDT
was 0.8822 as a fraction. These cover different sets of atoms. Only the
synthetic case exercises the audit's deliberately reversed confidence order.

**Label isolation.** The [offline join](../benchmarks/candidate_reference.py)
checks system ID, candidate ID, digest and returned bytes after selection. The
test discards the saved decision and maps each mock producer to one fixture ID.
The legacy runtime picks the higher-scoring incomplete output on both calls.
This verifies isolation and illustrates why the new eligibility check still
needs runtime integration. Repeat the check when capture supplies IDs directly.

## Verification

The generated OpenAPI documents matched for all six paths at baseline
`a9add5f` and on this branch. The API, database schema, orchestrator and runtime
configuration are unchanged. The new records are internal. No live request
writes them yet.

Run from the repository root in the ProPredict environment.

```sh
python -m pytest -q tests/test_candidate_contract*.py tests/test_boltz.py tests/test_orchestrator.py -k "not integration"
ruff check models/candidate_contract.py benchmarks/candidate_reference.py benchmarks/candidate_replay.py tests/test_candidate_contract*.py
ruff format --check models/candidate_contract.py benchmarks/candidate_reference.py benchmarks/candidate_replay.py tests/test_candidate_contract*.py
```

After the recorded replay, 127 tests passed and two GPU integration tests were deselected.
Ruff passed both checks. This run used no live workers or persistent database.
The separate `tests/test_api.py` suite clears its configured jobs table and was
excluded.

The offline tests do not require GPU access. They verify the file and decision
boundaries for these examples. They establish no pocket accuracy or policy
performance claim.
