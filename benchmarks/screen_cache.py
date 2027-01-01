"""Small content-addressed JSON cache for deterministic offline screening."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

_KEY = re.compile(r"[0-9a-f]{64}\Z")


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def fingerprint(value) -> str:
    """Return SHA256 for a stable JSON representation; reject non-JSON values."""
    return hashlib.sha256(_canonical(value)).hexdigest()


def file_digest(path: Path) -> str | None:
    """Hash a file's bytes, or return None when it does not exist."""
    path = Path(path)
    try:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except FileNotFoundError:
        return None


def _validate_key(key: str) -> None:
    if not isinstance(key, str) or _KEY.fullmatch(key) is None:
        raise ValueError("cache key must be a lowercase SHA256 hex digest")


def read_cache(folder: Path, key: str) -> dict | None:
    """Read a verified cache entry; treat malformed or mismatched entries as misses."""
    _validate_key(key)
    path = Path(folder) / f"{key}.json"
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(envelope, dict) or set(envelope) != {"key", "result", "checksum"}:
            return None
        result = envelope["result"]
        if envelope["key"] != key or not isinstance(result, dict):
            return None
        checksum = fingerprint({"key": key, "result": result})
        return result if envelope["checksum"] == checksum else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return None


def write_cache(folder: Path, key: str, result: dict) -> None:
    """Atomically store a checksummed JSON object under a validated digest key."""
    _validate_key(key)
    if not isinstance(result, dict):
        raise ValueError("cache result must be a dict")
    checksum = fingerprint({"key": key, "result": result})
    payload = _canonical({"key": key, "result": result, "checksum": checksum})
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, folder / f"{key}.json")
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
