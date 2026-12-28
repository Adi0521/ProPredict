"""Best-effort capture lifecycle shared by Celery and Modal predictions."""

import hashlib
import json
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from inspect import signature
from typing import BinaryIO, Callable, Literal
from uuid import UUID, uuid4

import config
from models.candidate_contract import Attempt, AttemptStatus, ResourceCost
from models.schemas import StructurePrediction
from orchestrator.capture_store import ArtifactEntry, CaptureStore

logger = logging.getLogger(__name__)
RunOutcome = Literal["completed", "failed", "cache_hit", "interrupted"]


@dataclass
class PendingAttempt:
    """Allocated before adapter execution so short-lived files get the correct owner."""

    store: CaptureStore
    attempt_id: UUID = field(default_factory=uuid4)
    artifact_count: int = 0
    recording_errors: int = 0

    def preserve(self, source: BinaryIO, name: str, rank: int | None, kind: str, units: str) -> ArtifactEntry:
        ref = self.store.preserve(source, kind=kind, extension=name.rsplit(".", 1)[-1], units=units)
        entry = ArtifactEntry(attempt_id=self.attempt_id, output_rank=rank, source_name=name, artifact=ref)
        self.store.append_artifact(entry)
        self.artifact_count += 1
        return entry

    def link_embedded_confidence(self, entry: ArtifactEntry) -> None:
        ref = entry.artifact.model_copy(update={"artifact_type": "ca_b_factor", "units": "fraction"})
        self.store.append_artifact(entry.model_copy(update={"artifact": ref}))
        self.artifact_count += 1

    def report_error(self, exc: Exception) -> None:
        self.recording_errors += 1
        logger.warning("Artifact capture failed for attempt %s (%s)", self.attempt_id, type(exc).__name__)


active_attempt: ContextVar[PendingAttempt | None] = ContextVar("active_attempt", default=None)


@dataclass
class CaptureRecorder:
    capture_id: UUID
    run_id: str
    store: CaptureStore
    started_at: datetime
    shadow_requested: bool
    system_id: str
    attempt_count: int = 0
    artifact_count: int = 0
    recording_errors: int = 0
    cache_lookup: str = "not_checked"
    cache_write: str = "not_attempted"
    cache_source: str | None = None
    cached_run_id: str | None = None

    def record_attempt(
        self,
        pending: PendingAttempt,
        backend: str,
        seed: int,
        started_at: datetime,
        start: float,
        prediction: StructurePrediction | None,
        error: BaseException | None,
        settings: Callable[[], dict],
    ) -> None:
        """Never let accounting failures replace the backend result or exception."""
        self.attempt_count += 1
        self.artifact_count += pending.artifact_count
        self.recording_errors += pending.recording_errors
        try:
            elapsed = time.monotonic() - start
            # The remote adapter's version string contains its configured URL.
            version = None if backend == "esmfold_remote" else getattr(prediction, "backend_version", None)
            fingerprint = json.dumps([backend, settings()], sort_keys=True)
            status = AttemptStatus.SUCCEEDED
            if error is not None:
                status = AttemptStatus.PARTIAL if pending.artifact_count else AttemptStatus.FAILED
            attempt = Attempt(
                attempt_id=pending.attempt_id,
                run_id=self.run_id,
                system_id=self.system_id,
                backend=backend,
                backend_version=version,
                seed=seed,
                config_fingerprint=hashlib.sha256(fingerprint.encode()).hexdigest(),
                started_at=started_at,
                finished_at=datetime.now(timezone.utc),
                cost=ResourceCost(wall_seconds=elapsed),
                status=status,
                failure_reason=type(error).__name__ if error is not None else None,
            )
            self.store.append_attempt(attempt)
        except Exception as exc:
            self.recording_errors += 1
            logger.warning("Candidate capture %s attempt recording failed (%s)", self.capture_id, type(exc).__name__)

    def write_state(self, outcome: RunOutcome | None = None) -> None:
        # A terminal prediction is independent of whether a replayable contract exists.
        manifest = {
            "capture_id": str(self.capture_id),
            "run_id": self.run_id,
            "started_at": self.started_at.isoformat(),
            "shadow_requested": self.shadow_requested,
            "system_id": self.system_id,
            "attempt_count": self.attempt_count,
            "artifact_count": self.artifact_count,
            "recording_errors": self.recording_errors,
            "cache_lookup": self.cache_lookup,
            "cache_write": self.cache_write,
            "cache_source": self.cache_source,
            "cached_run_id": self.cached_run_id,
            "status": "running" if outcome is None else "incomplete",
        }
        if outcome is not None:
            manifest.update(
                finished_at=datetime.now(timezone.utc).isoformat(),
                run_outcome=outcome,
                reason="interrupted" if outcome == "interrupted" else "no_contract",
            )
        self.store.write_manifest(manifest)


# Backend calls may originate in the core, an agent or a nested tool.
active_capture: ContextVar[CaptureRecorder | None] = ContextVar("active_capture", default=None)


def record_backend(backend: str, settings: Callable[[], dict] = dict):
    """Wrap a single invocation, inside any retry loop and outside adapter parsing."""

    def decorate(function):
        params = signature(function)
        seed_index = list(params.parameters).index("seed")
        default_seed = params.parameters["seed"].default

        @wraps(function)
        def tracked(*args, **kwargs):
            recorder = active_capture.get()
            if recorder is None:
                return function(*args, **kwargs)
            pending = PendingAttempt(recorder.store)
            token = active_attempt.set(pending)
            started_at = datetime.now(timezone.utc)
            start = time.monotonic()
            prediction = error = None
            try:
                prediction = function(*args, **kwargs)
                return prediction
            except BaseException as exc:
                error = exc
                raise
            finally:
                active_attempt.reset(token)
                seed = kwargs.get("seed", args[seed_index] if len(args) > seed_index else default_seed)
                recorder.record_attempt(pending, backend, seed, started_at, start, prediction, error, settings)

        return tracked

    return decorate


def start_capture(run_id: str, sequence: str = "", context: dict | None = None) -> CaptureRecorder | None:
    if not config.CANDIDATE_CAPTURE_ENABLED:
        return None
    try:
        capture_id = uuid4()
        system = json.dumps([sequence, context or {}], sort_keys=True)
        recorder = CaptureRecorder(
            capture_id=capture_id,
            run_id=run_id,
            system_id=hashlib.sha256(system.encode()).hexdigest(),
            store=CaptureStore(config.CANDIDATE_CAPTURE_DIR, capture_id),
            started_at=datetime.now(timezone.utc),
            shadow_requested=config.CANDIDATE_SHADOW_ENABLED,
        )
        recorder.write_state()
        return recorder
    except Exception as exc:
        # Avoid logging request contents, storage paths or exception payloads.
        logger.warning("Candidate capture initialization failed (%s)", type(exc).__name__)
        return None


def finish_capture(recorder: CaptureRecorder | None, outcome: RunOutcome) -> None:
    if recorder is None:
        return
    try:
        recorder.write_state(outcome)
    except Exception as exc:
        logger.warning("Candidate capture %s finalization failed (%s)", recorder.capture_id, type(exc).__name__)
