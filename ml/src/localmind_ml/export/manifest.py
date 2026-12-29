"""Immutable versioned model-manifest.json updater validated against shared schema."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from localmind_ml.contracts import validate_manifest


def upsert_manifest_entry(
    manifest_path: Path,
    entry: dict[str, Any],
    shared_dir: Path | None = None,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Insert a versioned model entry atomically; refuse mutating existing model_id SHA unless allow_overwrite=True."""
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"schema_version": 1, "models": []}

    models: list[dict[str, Any]] = list(manifest.get("models", []))
    target_id = entry["model_id"]
    replaced = False
    for idx, existing in enumerate(models):
        if existing.get("model_id") == target_id:
            if existing.get("sha256") != entry.get("sha256") and not allow_overwrite:
                raise ValueError(
                    f"Manifest entry '{target_id}' is immutable (existing sha256={existing.get('sha256')} != new sha256={entry.get('sha256')}). Bump model_id or pass allow_overwrite=True."
                )
            models[idx] = entry
            replaced = True
            break
    if not replaced:
        models.append(entry)

    updated: dict[str, Any] = {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "models": models,
    }
    validate_manifest(updated, shared_dir=shared_dir)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(updated, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(manifest_path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, manifest_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return updated
