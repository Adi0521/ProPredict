"""Filesystem storage for one capture. Only generated IDs enter directory names."""

import json
from pathlib import Path
from uuid import UUID


class CaptureStore:
    def __init__(self, root: str, capture_id: UUID):
        if not root.strip():
            raise ValueError("CANDIDATE_CAPTURE_DIR is empty")
        self.directory = Path(root) / str(capture_id)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=False)

    def write_manifest(self, manifest: dict) -> None:
        # One writer per capture. Interrupted writes leave the previous state intact.
        pending = self.directory / ".manifest.tmp"
        pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        pending.replace(self.directory / "manifest.json")
