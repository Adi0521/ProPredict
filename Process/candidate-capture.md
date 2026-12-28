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
