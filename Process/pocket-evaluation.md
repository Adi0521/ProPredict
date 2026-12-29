# Offline contract evaluation · Issue #12

December 28, 2026 · [Issue #12](https://github.com/Adi0521/ProPredict/issues/12) ·
[Study audit](../research_plan/pocket-reliability/ProPredict_Branch_and_Study_Audit.md)

## 1. Verify the capture before joining labels

Use [read_offline_capture](../benchmarks/offline_reader.py) with an original
request and independently supplied [reference rows](../benchmarks/candidate_reference.py).
The shared fixtures already contain a `request.json`. From the repository root,
this example reads both fixtures without supplying any labels.

```python
from pathlib import Path
from benchmarks.offline_reader import read_offline_capture

root = Path("tests/fixtures/candidate_contract")
for directory in (root, root / "recorded"):
    evaluation = read_offline_capture(directory)
    assert len(evaluation.attempts) == 3
    assert sum(row.eligible for row in evaluation.candidates) == 1
    assert evaluation.unresolved_reason == "no_resolved_labels"
```

For a worker capture, pass `request=` with `sequence_identity`,
`assembly_identity` and `ligand_identity` from the original request. A null
ligand identity means the request specified no ligand. Omitting the whole
request leaves the comparison unresolved. A stored request and a supplied
request must agree.

The [file reader](../benchmarks/candidate_replay.py) verifies the contract
and every referenced file under the capture directory. Evaluation requires
a complete manifest with a matching contract digest, schema, run and system
IDs, and separate counts for attempts, candidates, live decisions and shadow
decisions. Standalone fixtures have a request and no worker journals.
Low-level `load_verified_record` still permits diagnostic inspection of a
contract after a failed manifest write.

The evaluator verifies every supplied system ID, candidate UUID and structure
digest before returning any joined results. A duplicate reference or one
invalid row rejects the batch. Equal file hashes across attempts never merge
the outputs. The verified contract remains available as `evaluation.record`.

## 2. Keep unresolved outcomes visible

The reader retains each attempted call, its failure reason and all output
IDs. A failed call can have zero outputs. Candidate rows retain rank and
ownership. A failed or partial invocation cannot supply an eligible output.
An ineligible row has a null evaluated label and explicit reasons. Missing
labels, explicitly null labels and a measured `False` remain distinguishable.
A cache hit without fresh outputs has its own reason.

An offline `IdentityMapping` declares a canonical assembly and ligand pair
for one exact system, candidate and digest. Equivalent representations can
resolve to the same pair. Conflicting pairs yield `ambiguous_mapping`
regardless of order. A mapping cannot change the sequence or add a missing
ligand. These are reviewed identity declarations. The reader does not
infer molecular symmetry, calculate geometric scores or generate reference
labels.

## 3. Isolate runtime decisions

The [integration test](../tests/test_capture_replay.py) changes an offline
label before repeating each mocked request. It compares the public response,
progress, cache calls, selected structure digest and live policy outcome.
Each replay joins the changed label using the freshly captured candidate ID.
The synthetic fixture's live winner lacks a requested component and stays
ineligible. Its complete alternative receives the label. Runtime code and
the shared v1 contract remain unchanged.

## 4. Version the pilot and keep related systems together

The [v1 manifest](../benchmarks/pilot_manifest_v1.json) is a draft. No systems
have been enrolled. [PilotManifest](../benchmarks/pilot_manifest.py) checks
the following versioned rules. Changing a rule requires a new policy version.

| Version | Rule |
|---|---|
| `pilot-manifest-v1` | Use one row per stable system ID with a source ID and release. Mark ready only with 20 eligible pilot systems and four planned draws each. The 80 draws represent at most 20 independent systems. |
| `reference-eligibility-v1` | Review reference identity, completeness and correspondence before inspecting predictions. Record eligibility and a nonblank reason for every exclusion. Excluded systems remain in the grouping checks. Later prediction failures stay in the attempted set. |
| `grouped-splits-v1` | Assign one of `pilot`, `development`, `calibration` or `locked` to each system. Every shared protein family, pocket, ligand series or related-system ID must stay within a single split across all sources. |

Curators supply the four group IDs before assignment. Use the same
related-system ID for paired states and alternate preparations. Keep all
draws of one system on its row. If A and B share a family and B and C share
a ligand series, all three belong together, even when B is excluded. Scope
each group ID to its grouping field and use the same identifiers across
source releases. The validator checks assignments against those supplied
links. It cannot detect an unrecorded relationship.

Pilot rows support feasibility checks only. Use development for model
choice, calibration for threshold choice and locked data for frozen
comparisons. The pilot roster and data collection belong to the
[feasibility issue](https://github.com/Adi0521/ProPredict/issues/13).

## Verification

```sh
python -m pytest -q tests/test_offline*.py tests/test_pilot_manifest.py tests/test_capture_replay.py
```

The [publication tests](../tests/test_offline_publication.py) use the worker
recorder on temporary storage. [Reader tests](../tests/test_offline_reader.py)
cover both fixture banks, incomplete outputs, bad joins, equivalent and
ambiguous mappings. [Split tests](../tests/test_pilot_manifest.py) use
synthetic IDs to check counts, exclusions and cross-source leakage.
