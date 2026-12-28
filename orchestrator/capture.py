"""Best-effort capture lifecycle shared by Celery and Modal predictions."""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

import config
from orchestrator.capture_store import CaptureStore

logger = logging.getLogger(__name__)
RunOutcome = Literal["completed", "failed", "cache_hit", "interrupted"]


@dataclass
class CaptureRecorder:
    capture_id: UUID
    run_id: str
    store: CaptureStore
    started_at: datetime
    shadow_requested: bool

    def write_state(self, outcome: RunOutcome | None = None) -> None:
        # A terminal prediction is independent of whether a replayable contract exists.
        manifest = {
            "capture_id": str(self.capture_id),
            "run_id": self.run_id,
            "started_at": self.started_at.isoformat(),
            "shadow_requested": self.shadow_requested,
            "status": "running" if outcome is None else "incomplete",
        }
        if outcome is not None:
            manifest.update(
                finished_at=datetime.now(timezone.utc).isoformat(),
                run_outcome=outcome,
                reason="interrupted" if outcome == "interrupted" else "no_contract",
            )
        self.store.write_manifest(manifest)


def start_capture(run_id: str) -> CaptureRecorder | None:
    if not config.CANDIDATE_CAPTURE_ENABLED:
        return None
    try:
        capture_id = uuid4()
        recorder = CaptureRecorder(
            capture_id=capture_id,
            run_id=run_id,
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
