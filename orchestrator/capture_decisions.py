"""Audit the existing runtime. This module never selects a candidate or routes a job."""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import UUID, uuid4

from models.candidate_contract import Candidate, Decision, DecisionOutcome, Finding, SkippedStage
from models.schemas import PostProcessingResult


@dataclass
class LiveTrace:
    """Accumulate observed events. Each decision freezes the history up to that point."""

    settings: dict = field(default_factory=dict)
    considered: dict[UUID, None] = field(default_factory=dict)
    skipped: dict[str, tuple[str, str]] = field(default_factory=dict)
    observations: list[tuple[str, str, str]] = field(default_factory=list)

    def consider(self, candidate: Candidate | None) -> None:
        if candidate is not None:
            self.considered[candidate.candidate_id] = None

    def skip(self, stage: str, code: str, message: str) -> None:
        self.skipped[stage] = (code, message)

    def observe(self, code: str, message: str, severity: str = "info") -> None:
        self.observations.append((code, message, severity))

    def decision(
        self,
        run_id: str,
        system_id: str,
        selected: Candidate | None,
        stage: str,
        reason: str,
        post: PostProcessingResult | None,
        more_work: bool,
        threshold_mean: float | None,
    ) -> Decision:
        policy = "legacy_fixed"
        if self.settings.get("agent") and "agent" not in self.skipped:
            policy = "legacy_agent"
        if stage in ("cache_hit", "failed", "interrupted"):
            policy = "runtime"
        fingerprint = json.dumps([policy, self.settings], sort_keys=True)
        findings = [Finding(code=code, message=message, severity=level) for code, message, level in self.observations]
        findings.append(Finding(code=stage, message=reason, severity="info"))
        selected_id = selected.candidate_id if selected is not None else None
        if threshold_mean is not None:
            findings.append(
                Finding(
                    code="threshold_input",
                    message=(
                        f"Legacy mean pLDDT {threshold_mean}, accept threshold {self.settings['accept']}, "
                        f"refine threshold {self.settings['refine']}."
                    ),
                    severity="info",
                    candidate_id=selected_id,
                )
            )
        if post is not None:
            # Report the legacy values as observed, including after a transformation.
            # The score is not new predictor confidence or a calibrated support claim.
            findings.append(
                Finding(
                    code=f"live_{post.decision}",
                    message=f"Runtime returned {post.decision} with score {post.score:g} and {post.num_clashes} clashes.",
                    severity="info",
                    candidate_id=selected_id,
                )
            )
            if selected is None:
                findings.append(
                    Finding(
                        code="untracked_selection",
                        severity="warning",
                        message="The live output could not be linked to a captured candidate.",
                    )
                )
        return Decision(
            decision_id=uuid4(),
            system_id=system_id,
            run_id=run_id,
            policy_name=policy,
            policy_version="1.0.0",
            policy_fingerprint=hashlib.sha256(fingerprint.encode()).hexdigest(),
            considered_candidate_ids=tuple(self.considered),
            selected_candidate_id=selected_id,
            outcome=DecisionOutcome.ADDITIONAL_ACTION if more_work else DecisionOutcome.UNRESOLVED,
            findings=tuple(findings),
            skipped_stages=tuple(
                SkippedStage(stage=name, reason_code=code, message=message)
                for name, (code, message) in self.skipped.items()
            ),
            reason=reason,
            shadow_mode=False,
            created_at=datetime.now(timezone.utc),
        )
