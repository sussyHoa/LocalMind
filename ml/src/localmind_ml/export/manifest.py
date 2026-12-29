"""Immutable versioned model-manifest.json updater validated against shared schema."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from localmind_ml.contracts import validate_manifest


def upsert_manifest_entry(
    manifest_path: Path,
    entry: dict[str, Any],
    shared_dir: Path | None = None,
) -> dict[str, Any]:
    """Insert or update a model entry by model_id while preserving rollback entries."""
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"schema_version": 1, "models": []}

    models: list[dict[str, Any]] = list(manifest.get("models", []))
    target_id = entry["model_id"]
    replaced = False
    for idx, existing in enumerate(models):
        if existing.get("model_id") == target_id:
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
    manifest_path.write_text(
        json.dumps(updated, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return updated
