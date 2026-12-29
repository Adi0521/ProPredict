"""Read-only shadow check of declared identity and invocation status."""

import hashlib
import json
from datetime import datetime, timezone
from string import ascii_uppercase
from uuid import uuid4

from models.candidate_contract import AttemptStatus, CandidateContract, Decision, DecisionOutcome, Finding, SkippedStage

POLICY = "declared_identity"
VERSION = "1.0.0"
FINGERPRINT = hashlib.sha256(f"{POLICY}:{VERSION}:unique_successful_match".encode()).hexdigest()


def requested_identity(sequence: str, context: dict) -> dict | None:
    """Freeze the request independently of what any adapter actually produced."""
    if not isinstance(context, dict):
        return None
    copies = context.get("protein_copies", 1)
    ligands = context.get("ligands")
    if ligands is None:
        ligands = []
    if not sequence or type(copies) is not int or not 1 <= copies <= len(ascii_uppercase):
        return None
    if not isinstance(ligands, list):
        return None
    identities = []
    for ligand in ligands:
        value = ligand.get("smiles") if isinstance(ligand, dict) else None
        if not isinstance(value, str) or not value.strip():
            # A requested ligand with missing identity is not a protein-only request.
            return None
        identities.append(value)
    ligand_id = None
    if identities:
        ligand_id = identities[0] if len(identities) == 1 else json.dumps(identities, separators=(",", ":"))
    return {
        "sequence_identity": sequence,
        "assembly_identity": ",".join(ascii_uppercase[:copies]),
        "ligand_identity": ligand_id,
    }


def assess_eligibility(record: CandidateContract, request: dict | None) -> Decision:
    """Identify a unique match without ranking outputs or inferring scientific support."""
    eligible = record.eligible_candidates(**request) if request is not None else ()
    eligible_ids = {item.candidate_id for item in eligible}
    statuses = {attempt.attempt_id: attempt.status for attempt in record.attempts}
    findings = []
    if request is None:
        findings.append(
            Finding(code="unknown_request_identity", severity="warning", message="Request identity is incomplete.")
        )
    for item in record.candidates:
        status = statuses[item.attempt_id]
        if status != AttemptStatus.SUCCEEDED:
            code, message = "retained_output", f"Retained for audit only. Invocation status was {status.value}."
        elif request is None:
            continue
        elif item.candidate_id in eligible_ids:
            code, message = "eligible", "Successful invocation with matching declared identities."
        else:
            code, message = "identity_mismatch", "Declared sequence, assembly or ligand differs from the request."
        findings.append(
            Finding(
                code=code,
                severity="info" if code == "eligible" else "warning",
                message=message,
                candidate_id=item.candidate_id,
            )
        )

    live = next((row for row in reversed(record.decisions) if not row.shadow_mode), None)
    if live is not None and live.selected_candidate_id is not None and request is not None:
        matches = live.selected_candidate_id in eligible_ids
        findings.append(
            Finding(
                code="live_eligible" if matches else "live_ineligible",
                severity="info" if matches else "warning",
                message="Live selection passed the identity check."
                if matches
                else "Live selection failed the identity check.",
                candidate_id=live.selected_candidate_id,
            )
        )

    selected = None
    if request is None:
        reason = "Could not establish the requested identity."
    elif not eligible:
        reason = "No successful output matched the requested identity."
    elif len(eligible) > 1:
        reason = "Multiple successful outputs matched. This check does not rank them."
    else:
        selected = eligible[0].candidate_id
        reason = "One successful output matched the declared identity. Scientific support remains unresolved."
    return Decision(
        decision_id=uuid4(),
        run_id=record.run_id,
        system_id=record.system_id,
        policy_name=POLICY,
        policy_version=VERSION,
        policy_fingerprint=FINGERPRINT,
        considered_candidate_ids=tuple(item.candidate_id for item in record.candidates),
        selected_candidate_id=selected,
        outcome=DecisionOutcome.UNRESOLVED,
        findings=tuple(findings),
        skipped_stages=(
            SkippedStage(stage="assessment", reason_code="identity_only", message="No calibrated assessment ran."),
        ),
        reason=reason,
        shadow_mode=True,
        created_at=datetime.now(timezone.utc),
    )
