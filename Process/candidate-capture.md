# Candidate capture — issue #11

## Step 4 · Recorder lifecycle · December 28, 2026

[Issue #11](https://github.com/Adi0521/ProPredict/issues/11) calls for observing
each run while preserving the public response and existing live decisions.
The shared [prediction core](../orchestrator/tasks.py) starts a run-scoped
[recorder](../orchestrator/capture.py) before cache lookup and finalizes it
in a `finally` block. Both Celery and Modal use that entry point.

Capture defaults to off. Setting `CANDIDATE_CAPTURE_ENABLED=True` writes
`<CANDIDATE_CAPTURE_DIR>/<capture UUID>/manifest.json` on the worker.
The default root is `./captures`. Use a private persistent directory for retained
runs. The default root is excluded from Git and Docker build contexts. A custom
root needs equivalent protection. A generated UUID isolates concurrent runs
even when callers supply identical job IDs.

The manifest starts as `running`. Finalization records `completed`, `cache_hit`,
`failed` or `interrupted` as the run outcome. A cache hit retains the current
request ID in the manifest and leaves the cached response unchanged. The
[store](../orchestrator/capture_store.py) replaces the manifest atomically.
A hard stop or failed final write can leave the initial manifest in place.
Capture errors produce warnings without changing the returned prediction.

At this step all finalized captures are `incomplete`. Attempt records,
artifacts and validated contracts come later. `CANDIDATE_SHADOW_ENABLED`
requires capture and currently records intent only. No shadow policy runs.
Dedicated Docker and Modal storage mounts remain pending.

### Verification

[Lifecycle tests](../tests/test_capture.py) cover configuration, response and
progress parity, concurrent runs, cache hits, failure, interruption and storage
errors. The selected suite passed 137 tests and skipped two GPU integrations.
The tests use temporary storage and mocked backends.

```sh
python -m pytest -q tests/test_capture.py tests/test_boltz.py tests/test_orchestrator.py tests/test_candidate_contract*.py
ruff check config.py orchestrator/capture*.py orchestrator/tasks.py tests/test_capture.py
ruff format --check config.py orchestrator/capture*.py orchestrator/tasks.py tests/test_capture.py
```

## Step 5 · Attempt and cache accounting · December 28, 2026

The [recorder](../orchestrator/capture.py) now scopes each run to the current
execution context. The prediction core restores the previous context on exit.
The structure adapters record each finished call, including calls from nested
tools. The remote ESMFold adapter records one attempt per HTTP try. Retry
backoff falls outside the recorded wall time. No additional calls are made.

Each line of `attempts.jsonl` is a validated v1 Attempt. Repeated seeds get
distinct IDs. The system ID hashes the original request sequence and context.
The configuration fingerprint covers the backend and its selected settings.
Build labels are recorded separately when available. The remote endpoint URL
and raw exception text are excluded. The recorded failure reason is the
exception class. Unknown resources stay null.

The manifest counts backend attempts and recording errors separately. It
tracks Redis lookup and write outcomes. A cache hit records the cache key
digest and source run ID when available. It creates no fresh backend attempts.
The existing response still reports `total_seeds_tried` using its original
semantics. The capture count can differ when calls fail or retry.

The journal records calls on return or exception. A hard process stop can
lose an in-flight call. Captures remain incomplete until artifact and candidate
recording are connected. The adapter return boundary cannot yet distinguish
partial files left behind by a failed call.

### Verification

175 tests passed with three integration cases excluded. The separate Boltz
suite passed 24 tests and skipped two GPU tests. Ruff and whitespace checks
passed. Coverage includes retry exhaustion, repeated failed seeds, cache reuse
and errors, concurrent requests, and simultaneous storage and backend failures.

```sh
python -m pytest -q tests/test_capture.py tests/test_boltz.py tests/test_esmfold_local.py tests/test_orchestrator.py tests/test_candidate_contract*.py tests/test_agent.py -k "not integration"
python -m pytest -q tests/test_boltz.py
```

## Step 6 · Preserve original artifacts · December 28, 2026

An invocation now receives its ID before the adapter starts. The recorder
links each retained file to this ID in `artifacts.jsonl` and counts logical
references in the manifest. Each row contains the output rank when known,
original filename and a v1 artifact reference. Files live under
`artifacts/<sha256>.<format>` relative to the capture directory.

The [store](../orchestrator/capture_store.py) streams bytes into a temporary
file, verifies the stored digest and atomically publishes the file. Repeated
content within one capture shares storage after digest verification. Each
attempt and rank keeps its own reference. Storage errors increment the
recording error count and leave live decisions and exceptions unchanged.

- ESMFold preserves the local PDB text as UTF-8 or the remote response bytes.
  Embedded confidence and coordinate references share one file and carry
  separate units. HTTP error bodies and responses without atom records are
  excluded.
- Boltz retains recognized prediction CIFs, confidence summaries and NPZ
  archives for each rank before temporary cleanup. A single affinity summary
  belongs to rank zero. The capture skips symlinks, inputs and unrelated files.
  File recognition follows the current adapter's fixed input naming convention.
- An adapter exception after any artifact was journaled produces a partial
  attempt. An exception without retained artifacts produces a failed attempt.
  Both propagate unchanged to existing callers. Artifact presence alone
  establishes neither completeness nor validity.

The capture is still incomplete until candidate assembly and final contract
publication are implemented. No cloud mount or live policy changed here.

### Verification

[Artifact tests](../tests/test_capture_artifacts.py) replay the recorded
Boltz files with the real CIF converter and a mocked subprocess. A duplicated
rank and a test affinity summary exercise rank and deduplication behavior.
Two calls produced 22 references to six files. The public result matched the
uncaptured call. Further tests cover temporary cleanup, corrupt duplicate
detection, adapter exceptions, storage errors and PDB byte preservation.

The selected offline suite passed 183 tests with three integration cases
excluded. The standalone Boltz suite passed 24 with two GPU skips. Ruff and
whitespace checks passed.

```sh
python -m pytest -q tests/test_capture*.py tests/test_boltz.py tests/test_esmfold_local.py tests/test_orchestrator.py tests/test_candidate_contract*.py tests/test_agent.py -k "not integration"
python -m pytest -q tests/test_boltz.py
```

## Step 7 · Candidate lineage · December 28, 2026

The [recorder](../orchestrator/capture.py) groups artifact references by
attempt and output rank. It appends one v1 Candidate per unambiguous structure
to `candidates.jsonl`. Identical bytes can back distinct candidates. Each
candidate keeps the confidence references from its own group. Evidence without
a structure stays in the artifact journal. Partial results remain inspectable
and are excluded from selection by the existing contract.

Identity fields describe what the adapter was asked to produce. They do not
verify the file's chemical contents. ESMFold declares a single protein chain
and no ligand. Boltz uses the chain IDs and ligand strings in its actual input.
Multiple chain IDs are comma-separated and multiple ligand strings are stored
as an ordered JSON array. A fresh backend call starts a new root, even if a
prior call produced identical coordinates.

The fixed loop and agent identify the current output by its prediction object.
A weak reference distinguishes separate objects with identical fields without
keeping their coordinates in memory after use. For Boltz the candidate hash
covers the native CIF. The corresponding PDB is the live representation used
to check the next transformation input.

A relaxation creates a separate attempt. Its output is a child of the current
candidate only when the input matches the selected representation. The child
has its own digest and no inherited confidence. A rejected child remains in
the journal while its parent stays current. A missing or mismatched parent
keeps the artifact and reports a recording error. An incomplete capture with
a successful call but no candidate cannot form a valid v1 snapshot.

The recorder can validate an in-memory snapshot. The test suite also exports
a snapshot and checks it through the existing offline reader. Runtime contract
publication, decision history and shadow policy execution remain pending.
The public response, including legacy scoring behavior, is unchanged.

### Verification

The [artifact tests](../tests/test_capture_artifacts.py) cover duplicate
content, multiple ranks, confidence ownership, repeated transformations,
unknown parents and adapter errors. The [runtime tests](../tests/test_capture.py)
exercise both adoption and rejection in the fixed path. The Step 6 test
commands passed 190 tests with three integrations deselected. The separate
Boltz run passed 24 tests with two GPU skips. Ruff and whitespace checks passed.

## Step 8 · Live decisions and skipped stages · December 28, 2026

The [recorder](../orchestrator/capture.py) appends validated v1 decisions to
`decisions.jsonl` and counts successful writes in the manifest. Each entry
freezes the candidates considered so far, the current selection, the policy
fingerprint, findings and reasons for skipped stages. Stored ranks that the
live pipeline never saw stay out of the considered list. Cache hits and
terminal failures record no new selection.

The fixed path records the initial threshold check, each reassessment and
the final result. This preserves the original choice when validation later
escalates it. The agent path records the final result and distinguishes an
explicit decision, an implicit escalation and a fallback to threshold scoring.
Raw agent reasoning and exception messages stay out of the journal.

The [decision mapping](../orchestrator/capture_decisions.py) preserves
`live_accept`, `live_refine` and `live_escalate` as findings. The contract
outcome is `additional_action` when another fixed iteration is planned and
`unresolved` otherwise. A legacy acceptance establishes no pocket reliability
claim. All entries are live. Shadow execution and runtime publication of
`contract.json` remain pending.

### Verification

The Step 6 commands passed 199 tests with three integrations deselected.
The separate Boltz run passed 24 tests with two GPU skips. Repository-wide
Ruff checks and the whitespace check passed. Tests cover score and threshold
differences, skipped stages, agent fallback, later escalation, write failures
and replay of a test-only snapshot containing identical files across ranks.

## Step 9 · Shadow eligibility check · December 28, 2026

Set both `CANDIDATE_CAPTURE_ENABLED=True` and `CANDIDATE_SHADOW_ENABLED=True`
to enable the [shadow check](../orchestrator/capture_shadow.py). Both default
to off. After the live path finishes, the recorder checks the captured outputs
against the original request and writes one decision to `shadow_decisions.jsonl`.
The live journal and its count stay separate. The in-memory v1 snapshot
includes both, with the shadow decision last.

The check uses [PR #10 eligibility](candidate-contract.md). All outputs remain
visible. Only successful invocations with matching declared sequence, chain
IDs and ordered ligand identities qualify. A missing ligand identifier makes
the request identity unknown. A failed or partial output stays ineligible
even when a successful retry has identical bytes.

The shadow decision names a candidate only for a unique match. It records
whether the live choice qualified when the request and selection are known.
Multiple matches require a ranking policy, so this check leaves them unranked.
All outcomes remain `unresolved`. Declared identities alone cannot verify file
contents or establish pocket reliability.

The manifest tracks `shadow_status` and `shadow_decision_count`. Cache hits,
interruptions, capture errors and missing links to live selections skip the
check. A normal backend failure can still leave an auditable bank with zero
eligible outputs. A shadow error leaves the live result intact. Runtime
publication of a verified `contract.json` remains pending.

### Verification

[Shadow tests](../tests/test_capture_shadow.py) replay both shared fixture
banks with and without the matching output. [Runtime tests](../tests/test_capture.py)
exercise a disagreement and compare the response, cache payload and progress
events with capture disabled and enabled. They also cover missing identities,
failed retries, interruptions, cache hits and shadow errors.
The Step 6 commands passed 210 tests with three integrations deselected.
The separate Boltz run passed 24 tests with two GPU skips. Repository-wide
Ruff and whitespace checks passed.

## Step 10 · Publish replayable contracts · December 28, 2026

The [recorder](../orchestrator/capture.py) builds a v1 snapshot after the live
and optional shadow decisions. The [store](../orchestrator/capture_store.py)
writes it to a temporary file, reads it back, validates the schema and checks
equality with the snapshot. It streams each distinct referenced file through
SHA-256 again, including confidence files. Missing files, unexpected paths,
symbolic links and changed bytes prevent publication. Only a verified file
is renamed to `contract.json`.

The final manifest records the schema version and SHA-256 of the published
contract. A `complete` capture can describe a failed prediction with no
outputs or a cache hit with no fresh attempts. Check `run_outcome` before
counting predictions. The cache source stays in the manifest. Interrupted
runs, recording errors, untracked selections, missing final decisions and
publication failures leave an `incomplete` manifest with a reason. The
journals remain available for diagnosis.

For runtime replay, require `manifest.json` status `complete`, compare the
digest of `contract.json` with `contract_sha256`, then call the existing
[offline reader](../benchmarks/candidate_replay.py) on the capture directory.
The reader checks contract references and artifact bytes. It also supports
standalone fixtures, so it does not enforce the runtime manifest checks.
The two files are renamed separately. A stop or failed final manifest write
can leave a valid contract alongside a `running` manifest. Exclude that
directory from completed runs.

### Verification

The [runtime tests](../tests/test_capture.py) now replay from disk, including
retries, cache reuse, concurrent runs, transformations and shadow disagreement.
The [artifact tests](../tests/test_capture_artifacts.py) reopen recorded ranks
and partial outputs. Fault tests cover damaged contract data, changed confidence
and structure files, missing files, links and failed renames. Live responses
remained intact. The Step 6 commands passed 218 tests with three integrations
deselected. The separate Boltz run passed 24 tests with two GPU skips.
Repository-wide Ruff and whitespace checks passed.

## Step 11 · Persistent worker storage · December 28, 2026

The prediction workers mount storage at `/var/lib/propredict/captures`.
The volume can be provisioned with the worker even when capture is disabled.
Both flags still default to `False`. Set `CANDIDATE_CAPTURE_ENABLED=True`
to retain runs and optionally `CANDIDATE_SHADOW_ENABLED=True` to record
shadow checks. Standalone workers continue to use `CANDIDATE_CAPTURE_DIR`.

- [Compose](../docker-compose.yml) attaches the named volume
  `candidate_captures` only to `celery_worker`. Set the flags in the Compose
  environment or project `.env` and recreate the worker to pick up changes.
  Explicit environment values for the three capture settings take priority
  over the bind-mounted `.env`. This keeps writes outside the source tree
  shared with the API.
- [Modal](../modal_app.py) attaches `propredict-candidate-captures` only to
  `run_prediction`. Configure the flags in `propredict-secrets`. A final
  [worker setting](https://modal.com/docs/guide/secrets) pins the directory
  to the mount. With capture enabled the wrapper calls
  [Volume.commit](https://modal.com/docs/guide/volumes) after the core closes
  its files, including on failures. A commit error logs the exception type
  and preserves the original result or exception. A local `complete` manifest
  alone cannot confirm that the remote commit succeeded.

The volumes are independent. Keep access restricted because the files can
contain submitted sequences, structures and ligand identities. No automatic
expiration is configured. Check the persisted directory using the Step 10
manifest and replay checks before including a run in a collection.

### Verification

[Worker tests](../tests/test_capture_workers.py) check mount isolation,
configuration precedence, commit timing, disabled capture, progress cleanup
and storage failures. The Step 6 suite plus `tests/test_pyproject_deps.py`
passed 234 tests with three integrations deselected. The standalone Boltz
run passed 24 tests with two GPU skips. Ruff and whitespace checks passed.
Compose configuration rendered with both flag settings. The installed Modal
SDK loaded the application locally. These checks used mocked storage and
did not start containers or deploy workers.

## Step 12 · Issue #11 acceptance review · December 28, 2026

The review of [issue #11](https://github.com/Adi0521/ProPredict/issues/11)
found two gaps. An adapter that raised after writing files could lose the
build label because it never returned a prediction. The recorder now checks
the available local build information for retained outputs. If lookup fails,
the version stays null and the original exception and files remain available.
The shared fixtures also needed a direct comparison through the prediction
core with capture off, capture alone and capture plus shadow checks.

| Acceptance criterion | Evidence | Result |
|---|---|---|
| Invocation history and output identity | [Runtime tests](../tests/test_capture.py) cover retries, cache hits, repeated seeds and failures. [Artifact tests](../tests/test_capture_artifacts.py) retain partial outputs and distinguish ranks with identical content. | Passed offline |
| Artifacts, units, builds, costs and lineage | [Replay tests](../tests/test_capture_replay.py) compare each output with its source attempt, rank, digest, evidence types, units and build. Artifact tests cover partial build lookup and transformed children. | Passed offline |
| Live and shadow decisions | [Shadow tests](../tests/test_capture_shadow.py) cover failed and partial outputs, identical retries and ambiguous matches. Runtime tests check separate journals, skipped stages and unchanged live behavior. | Passed offline |
| Shared fixture replay and compatibility | [Both fixtures](../tests/fixtures/candidate_contract/README.md) passed all three modes. Full response dictionaries, progress events, Redis calls and live selections matched. The offline reader verified published files and joined reference labels using fresh candidate IDs. | Passed offline |

The comparison fixes the response clock and random draws. The synthetic
adapter maps the fixture's `assembly-A` to the runtime chain `A`. Its
higher-scoring incomplete output still wins live, and the shadow check
identifies the single matching output. The recorded replay uses the real
adapter parsers with stored model and CLI outputs. The build labels come
from the fixture. Wall time measures the local replay. GPU cost stays unknown.

The Step 11 suite passed 238 tests with three integrations deselected.
The separate Boltz run passed 24 tests with two GPU skips. Repository-wide
Ruff and whitespace checks passed. The review used no live services. Storage
across a real worker restart and remote volume persistence remain untested.
