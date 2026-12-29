"""Best-effort capture lifecycle shared by Celery and Modal predictions."""

import hashlib
import io
import json
import logging
import time
import weakref
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from inspect import signature
from typing import BinaryIO, Callable, Literal
from uuid import UUID, uuid4

import config
from models.candidate_contract import Attempt, AttemptStatus, Candidate, CandidateContract, Decision, ResourceCost
from models.schemas import PostProcessingResult, StructurePrediction
from orchestrator.capture_decisions import LiveTrace
from orchestrator.capture_shadow import assess_eligibility, requested_identity
from orchestrator.capture_store import ArtifactEntry, CaptureStore

logger = logging.getLogger(__name__)
RunOutcome = Literal["completed", "failed", "cache_hit", "interrupted"]


@dataclass
class PendingAttempt:
    """Allocated before adapter execution so short-lived files get the correct owner."""

    store: CaptureStore
    sequence: str | None
    assembly: str = "A"
    ligand: str | None = None
    parent_id: UUID | None = None
    attempt_id: UUID = field(default_factory=uuid4)
    entries: list[ArtifactEntry] = field(default_factory=list)
    recording_errors: int = 0

    def preserve(self, source: BinaryIO, name: str, rank: int | None, kind: str, units: str) -> ArtifactEntry:
        ref = self.store.preserve(source, kind=kind, extension=name.rsplit(".", 1)[-1], units=units)
        entry = ArtifactEntry(attempt_id=self.attempt_id, output_rank=rank, source_name=name, artifact=ref)
        self.store.append_artifact(entry)
        self.entries.append(entry)
        return entry

    def link_embedded_confidence(self, entry: ArtifactEntry) -> None:
        ref = entry.artifact.model_copy(update={"artifact_type": "ca_b_factor", "units": "fraction"})
        confidence = entry.model_copy(update={"artifact": ref})
        self.store.append_artifact(confidence)
        self.entries.append(confidence)

    def candidates(self, finished_at: datetime) -> list[Candidate]:
        """Join by rank within this invocation only. Never infer parentage from a digest."""
        if self.entries and not self.sequence:
            raise ValueError("Cannot establish the candidate's source identity")
        groups: dict[int | None, list[ArtifactEntry]] = {}
        for entry in self.entries:
            groups.setdefault(entry.output_rank, []).append(entry)

        outputs = []
        for rank, entries in groups.items():
            structures = [e.artifact for e in entries if e.artifact.artifact_type == "structure"]
            if not structures:
                # Orphan evidence stays in the artifact journal for diagnostics.
                continue
            if len(structures) != 1:
                raise ValueError("Ambiguous structure rank in captured invocation")
            outputs.append(
                Candidate(
                    candidate_id=uuid4(),
                    attempt_id=self.attempt_id,
                    parent_candidate_id=self.parent_id,
                    structure_hash=structures[0].sha256,
                    structure_artifact=structures[0],
                    output_rank=rank,
                    sequence_identity=self.sequence,
                    assembly_identity=self.assembly,
                    ligand_identity=self.ligand,
                    confidence_artifacts=tuple(e.artifact for e in entries if e.artifact.artifact_type != "structure"),
                    created_at=finished_at,
                )
            )
        return outputs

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
    request_identity: dict | None = field(default=None, repr=False)
    shadow_status: str = "disabled"
    shadow_decision: Decision | None = None
    attempt_count: int = 0
    artifact_count: int = 0
    recording_errors: int = 0
    cache_lookup: str = "not_checked"
    cache_write: str = "not_attempted"
    cache_source: str | None = None
    cached_run_id: str | None = None
    attempts: list[Attempt] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    trace: LiveTrace = field(default_factory=LiveTrace)
    current: Candidate | None = None
    _current_pdb: str | None = field(default=None, repr=False)
    # No private IDs on response objects. Guard against Python reusing an object ID.
    _sources: dict[int, tuple[weakref.ReferenceType, Candidate]] = field(default_factory=dict, repr=False)

    def source_for(self, prediction: StructurePrediction) -> Candidate | None:
        source = self._sources.get(id(prediction))
        return source[1] if source and source[0]() is prediction else None

    def select(self, prediction: StructurePrediction) -> None:
        self.adopt(self.source_for(prediction), prediction.structure_pdb)

    def adopt(self, candidate: Candidate | None, pdb: str) -> None:
        # A native CIF and the PDB passed to the next tool have different file hashes.
        self.current = candidate
        self._current_pdb = pdb if candidate is not None else None
        self.trace.consider(candidate)

    def parent_for(self, pdb: str) -> Candidate | None:
        return self.current if self._current_pdb == pdb else None

    def snapshot(self) -> CandidateContract:
        """Validate the lineage captured so far without declaring the run complete."""
        return CandidateContract(
            schema_version="1.0.0",
            system_id=self.system_id,
            run_id=self.run_id,
            attempts=tuple(self.attempts),
            candidates=tuple(self.candidates),
            decisions=tuple(self.decisions) + ((self.shadow_decision,) if self.shadow_decision else ()),
            created_at=datetime.now(timezone.utc),
        )

    def record_decision(
        self,
        stage: str,
        reason: str,
        post: PostProcessingResult | None = None,
        *,
        more_work: bool = False,
        threshold_mean: float | None = None,
    ) -> None:
        try:
            decision = self.trace.decision(
                self.run_id,
                self.system_id,
                self.current if post is not None else None,
                stage,
                reason,
                post,
                more_work,
                threshold_mean,
            )
            self.store.append_decision(decision)
            self.decisions.append(decision)
        except Exception as exc:
            self.recording_errors += 1
            logger.warning("Candidate capture %s decision recording failed (%s)", self.capture_id, type(exc).__name__)

    def incomplete_reason(self, outcome: RunOutcome) -> str | None:
        if outcome == "interrupted":
            return "interrupted"
        if self.recording_errors or self.attempt_count != len(self.attempts):
            return "recording_error"
        if any(finding.code == "untracked_selection" for row in self.decisions for finding in row.findings):
            return "untracked_selection"
        if outcome == "completed" and (
            not self.decisions
            or self.decisions[-1].selected_candidate_id is None
            or not any(finding.code == "final" for finding in self.decisions[-1].findings)
        ):
            return "missing_final_decision"
        return None

    def record_shadow(self, outcome: RunOutcome) -> None:
        if not self.shadow_requested:
            return
        if outcome in ("cache_hit", "interrupted"):
            self.shadow_status = f"skipped_{outcome}"
            return
        if self.incomplete_reason(outcome):
            # A missing sibling could turn an ambiguous match into a unique one.
            self.shadow_status = "incomplete_capture"
            return
        try:
            decision = assess_eligibility(self.snapshot(), self.request_identity)
            self.store.append_decision(decision)
            self.shadow_decision = decision
            self.shadow_status = "recorded"
        except Exception as exc:
            self.shadow_status = "error"
            self.recording_errors += 1
            logger.warning("Candidate capture %s shadow check failed (%s)", self.capture_id, type(exc).__name__)

    def record_attempt(
        self,
        pending: PendingAttempt,
        backend: str,
        seed: int | None,
        started_at: datetime,
        start: float,
        prediction: StructurePrediction | None,
        error: BaseException | None,
        settings: Callable[[], dict],
        partial_version: Callable[[], str | None] | None = None,
    ) -> Candidate | None:
        """Never let accounting failures replace the backend result or exception."""
        self.attempt_count += 1
        self.artifact_count += len(pending.entries)
        self.recording_errors += pending.recording_errors
        try:
            elapsed = time.monotonic() - start
            # The remote adapter's version string contains its configured URL.
            version = None if backend == "esmfold_remote" else getattr(prediction, "backend_version", None)
            fingerprint = json.dumps([backend, settings()], sort_keys=True)
            status = AttemptStatus.SUCCEEDED
            if error is not None:
                status = AttemptStatus.PARTIAL if pending.entries else AttemptStatus.FAILED
                # A retained file can outlive a call that never returned a prediction.
                if status == AttemptStatus.PARTIAL and partial_version is not None:
                    try:
                        version = partial_version()
                    except Exception as exc:
                        logger.warning("Partial output build unavailable (%s)", type(exc).__name__)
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
            self.attempts.append(attempt)
            if status != AttemptStatus.SUCCEEDED:
                self.trace.observe(
                    "attempt_" + status.value, f"{backend} attempt {attempt.attempt_id} was {status.value}.", "warning"
                )
            outputs = pending.candidates(attempt.finished_at)
            if status == AttemptStatus.SUCCEEDED and not outputs and not pending.recording_errors:
                raise ValueError("Successful call has no captured structure")
            primary = None
            for candidate in outputs:
                self.store.append_candidate(candidate)
                self.candidates.append(candidate)
                if candidate.output_rank in (None, 0) and status == AttemptStatus.SUCCEEDED:
                    primary = candidate
            if primary is not None and prediction is not None:
                self._sources[id(prediction)] = (weakref.ref(prediction), primary)
            return primary
        except Exception as exc:
            self.recording_errors += 1
            logger.warning("Candidate capture %s attempt recording failed (%s)", self.capture_id, type(exc).__name__)
            return None

    def _publish(self, outcome: RunOutcome) -> dict[str, str]:
        """Return manifest fields independently of whether live prediction succeeded."""
        reason = self.incomplete_reason(outcome)
        if reason:
            return {"status": "incomplete", "reason": reason}
        try:
            record = self.snapshot()
            digest = self.store.publish_contract(record)
            return {"status": "complete", "schema_version": record.schema_version, "contract_sha256": digest}
        except Exception as exc:
            self.recording_errors += 1
            logger.warning("Candidate capture %s publication failed (%s)", self.capture_id, type(exc).__name__)
            return {"status": "incomplete", "reason": "publication_failed"}

    def write_state(self, outcome: RunOutcome | None = None) -> None:
        publication = self._publish(outcome) if outcome is not None else {"status": "running"}
        manifest = {
            "capture_id": str(self.capture_id),
            "run_id": self.run_id,
            "started_at": self.started_at.isoformat(),
            "shadow_requested": self.shadow_requested,
            "shadow_status": self.shadow_status,
            "shadow_decision_count": int(self.shadow_decision is not None),
            "system_id": self.system_id,
            "attempt_count": self.attempt_count,
            "candidate_count": len(self.candidates),
            "decision_count": len(self.decisions),
            "artifact_count": self.artifact_count,
            "recording_errors": self.recording_errors,
            "cache_lookup": self.cache_lookup,
            "cache_write": self.cache_write,
            "cache_source": self.cache_source,
            "cached_run_id": self.cached_run_id,
            **publication,
        }
        if outcome is not None:
            manifest.update(
                finished_at=datetime.now(timezone.utc).isoformat(),
                run_outcome=outcome,
            )
        self.store.write_manifest(manifest)


# Backend calls may originate in the core, an agent or a nested tool.
active_capture: ContextVar[CaptureRecorder | None] = ContextVar("active_capture", default=None)


def note_selection(prediction: StructurePrediction, considered: list[StructurePrediction] | None = None) -> None:
    """Follow the live choice without changing it or guessing a match by file hash."""
    recorder = active_capture.get()
    if recorder is not None:
        for item in considered or ():
            recorder.trace.consider(recorder.source_for(item))
        recorder.select(prediction)


def capture_relaxation(transform: Callable[[str], tuple[str, float]], pdb: str) -> tuple[str, float, Candidate | None]:
    """Keep the original output and a separate child even if the live loop rejects the child."""
    recorder = active_capture.get()
    if recorder is None:
        updated, score = transform(pdb)
        return updated, score, None

    parent = recorder.parent_for(pdb)
    pending = PendingAttempt(recorder.store, sequence=None)
    if parent is not None:
        pending.sequence = parent.sequence_identity
        pending.assembly = parent.assembly_identity
        pending.ligand = parent.ligand_identity
        pending.parent_id = parent.candidate_id
    started_at = datetime.now(timezone.utc)
    start = time.monotonic()
    error = None
    try:
        updated, score = transform(pdb)
        try:
            pending.preserve(io.BytesIO(updated.encode()), "relaxed.pdb", None, "structure", "angstrom")
        except Exception as exc:
            pending.report_error(exc)
    except BaseException as exc:
        error = exc
        raise
    finally:
        child = recorder.record_attempt(pending, "rosetta_relax", None, started_at, start, None, error, dict)
    return updated, score, child


def record_backend(
    backend: str, settings: Callable[[], dict] = dict, *, partial_version: Callable[[], str | None] | None = None
):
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
            pending = PendingAttempt(recorder.store, sequence=args[0] if args else kwargs.get("sequence"))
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
                recorder.record_attempt(
                    pending, backend, seed, started_at, start, prediction, error, settings, partial_version
                )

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
            shadow_status="pending" if config.CANDIDATE_SHADOW_ENABLED else "disabled",
            request_identity=requested_identity(sequence, context or {}) if config.CANDIDATE_SHADOW_ENABLED else None,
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
    if outcome == "cache_hit":
        recorder.trace.skip("pipeline", "cache_hit", "Reused the cached response without a fresh prediction.")
        recorder.record_decision(outcome, "Returned a cached result without making a new selection.")
    elif outcome in ("failed", "interrupted"):
        recorder.record_decision(outcome, f"Run {outcome} before a final response was available.")
    recorder.record_shadow(outcome)
    try:
        recorder.write_state(outcome)
    except Exception as exc:
        logger.warning("Candidate capture %s finalization failed (%s)", recorder.capture_id, type(exc).__name__)
