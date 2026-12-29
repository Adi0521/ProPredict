import io
import logging
import time
from typing import List

import requests

from config import (
    ESMFOLD_API_URL,
    ESMFOLD_LOCAL,
    ESMFOLD_MODEL_NAME,
    ESMFOLD_RETRIES,
    ESMFOLD_TIMEOUT,
)
from models.schemas import StructurePrediction
from orchestrator.capture import active_attempt, record_backend

logger = logging.getLogger(__name__)

_esmfold_model = None
_esmfold_tokenizer = None


def _get_esmfold_local():
    """Lazy-load the ESMFold model and tokenizer (heavy — only once per worker)."""
    global _esmfold_model, _esmfold_tokenizer
    if _esmfold_model is None:
        import torch
        from transformers import AutoTokenizer, EsmForProteinFolding  # type: ignore

        logger.info(f"Loading ESMFold model: {ESMFOLD_MODEL_NAME}")
        _esmfold_tokenizer = AutoTokenizer.from_pretrained(ESMFOLD_MODEL_NAME)
        _esmfold_model = EsmForProteinFolding.from_pretrained(ESMFOLD_MODEL_NAME)
        _esmfold_model.eval()
        if torch.cuda.is_available():
            _esmfold_model = _esmfold_model.cuda()
        elif torch.backends.mps.is_available():
            _esmfold_model = _esmfold_model.to("mps")
        logger.info("ESMFold model loaded.")
    return _esmfold_model, _esmfold_tokenizer


def _parse_plddt_from_pdb(pdb_string: str) -> List[float]:
    """
    Extract per-residue pLDDT from ESMFold PDB output.
    ESMFold stores pLDDT in the B-factor column of CA atoms as a 0–1 fraction.
    Multiply by 100 to normalise to the standard 0–100 scale used by thresholds.
    """
    scores: List[float] = []
    for line in pdb_string.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                scores.append(float(line[60:66].strip()) * 100)
            except ValueError:
                pass
    return scores


def _capture_pdb(text: str, has_scores: bool, response: requests.Response | None = None) -> None:
    attempt = active_attempt.get()
    if attempt is None:
        return
    try:
        # Avoid archiving error pages served with a successful HTTP status.
        if not any(line.startswith(("ATOM  ", "HETATM")) for line in text.splitlines()):
            return
        content = response.content if response is not None else text.encode("utf-8")
        # The same file stores coordinates and raw confidence in different units.
        entry = attempt.preserve(io.BytesIO(content), "prediction.pdb", None, "structure", "angstrom")
        if has_scores:
            attempt.link_embedded_confidence(entry)
    except Exception as exc:
        attempt.report_error(exc)


@record_backend("esmfold_remote", lambda: {"timeout": ESMFOLD_TIMEOUT, "retries": ESMFOLD_RETRIES})
def _request_esmfold_once(sequence: str, seed: int = 0) -> StructurePrediction:
    response = requests.post(
        ESMFOLD_API_URL,
        data=sequence,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=ESMFOLD_TIMEOUT,
    )
    response.raise_for_status()

    pdb_string = response.text
    plddt_scores = _parse_plddt_from_pdb(pdb_string)
    _capture_pdb(pdb_string, bool(plddt_scores), response)

    if not plddt_scores:
        raise ValueError("No CA atoms found in ESMFold PDB output — response may be malformed")

    mean_plddt = sum(plddt_scores) / len(plddt_scores)
    logger.info(f"ESMFold remote call succeeded. Mean pLDDT: {mean_plddt:.2f}")

    return StructurePrediction(
        structure_pdb=pdb_string,
        plddt_scores=plddt_scores,
        mean_plddt=mean_plddt,
        seed=seed,
        model_name="esmfold",
        # The hosted API does not report which checkpoint served the request, so
        # name the endpoint rather than invent a version we cannot verify.
        backend_version=f"esmatlas-api:{ESMFOLD_API_URL}",
    )


def _call_esmfold_remote(sequence: str, seed: int = 0) -> StructurePrediction:
    """
    Call the ESMFold REST API with retries (fallback when ESMFOLD_LOCAL=False).

    ESMFold endpoint accepts a raw amino acid sequence as the POST body
    (application/x-www-form-urlencoded) and returns a PDB string.
    pLDDT scores are embedded in the B-factor column of CA atoms.
    """
    for attempt in range(ESMFOLD_RETRIES):
        try:
            logger.info(f"ESMFold API call attempt {attempt + 1}/{ESMFOLD_RETRIES}")
            return _request_esmfold_once(sequence, seed)
        except requests.exceptions.RequestException as e:
            logger.warning(f"ESMFold API call failed (attempt {attempt + 1}): {e}")
            if attempt < ESMFOLD_RETRIES - 1:
                time.sleep(2**attempt)
            else:
                logger.error(f"ESMFold API failed after {ESMFOLD_RETRIES} attempts")
                raise


@record_backend("esmfold_local", lambda: {"model": ESMFOLD_MODEL_NAME}, partial_version=lambda: ESMFOLD_MODEL_NAME)
def call_esmfold_local(sequence: str, seed: int = 0) -> StructurePrediction:
    """
    Run ESMFold locally via HuggingFace Transformers.

    ESMFold is deterministic — the seed parameter does not affect output. When
    ENSEMBLE_NUM_SEEDS > 1, the ensemble loop will call this N times but receive
    identical structures. This is a known limitation of ESMFold, not a ProPredict bug.
    """
    import torch

    model, tokenizer = _get_esmfold_local()

    logger.info(f"ESMFold local inference on sequence of length {len(sequence)}")
    inputs = tokenizer(sequence, return_tensors="pt", add_special_tokens=False)

    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output = model(**inputs)

    pdb_string = model.output_to_pdb(output)[0]
    plddt_scores = _parse_plddt_from_pdb(pdb_string)
    _capture_pdb(pdb_string, bool(plddt_scores))

    if not plddt_scores:
        raise ValueError("No CA atoms found in ESMFold local output — model output may be malformed")

    mean_plddt = sum(plddt_scores) / len(plddt_scores)
    logger.info(f"ESMFold local inference succeeded. Mean pLDDT: {mean_plddt:.2f}")

    return StructurePrediction(
        structure_pdb=pdb_string,
        plddt_scores=plddt_scores,
        mean_plddt=mean_plddt,
        seed=seed,
        model_name="esmfold_local",
        # The checkpoint is what determines the output here, so that is the version.
        backend_version=ESMFOLD_MODEL_NAME,
    )


def call_esmfold_api(sequence: str, seed: int = 0) -> StructurePrediction:
    """Dispatch to local model or remote API based on ESMFOLD_LOCAL flag."""
    if ESMFOLD_LOCAL:
        return call_esmfold_local(sequence, seed)
    return _call_esmfold_remote(sequence, seed)
