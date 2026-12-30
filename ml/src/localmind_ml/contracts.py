"""Loaders and schema validators for shared/ cross-platform contracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

DEFAULT_SHARED_DIR = Path(__file__).resolve().parents[3] / "shared"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def load_chunking_config(shared_dir: Path | None = None) -> dict[str, Any]:
    """Load the shared chunking & Vietnamese normalization configuration."""
    base = shared_dir if shared_dir is not None else DEFAULT_SHARED_DIR
    return _read_json(base / "chunking-config.json")


def load_prompt_templates(shared_dir: Path | None = None) -> dict[str, Any]:
    """Load the shared bilingual RAG prompt templates."""
    base = shared_dir if shared_dir is not None else DEFAULT_SHARED_DIR
    return _read_json(base / "prompt-templates.json")


def load_golden_fixtures(shared_dir: Path | None = None) -> dict[str, Any]:
    """Load cross-language parity fixtures shared with the Android app."""
    base = shared_dir if shared_dir is not None else DEFAULT_SHARED_DIR
    return _read_json(base / "golden-fixtures.json")


def validate_manifest(manifest: dict[str, Any], shared_dir: Path | None = None) -> None:
    """Validate a model manifest dict against shared/model-manifest.schema.json."""
    base = shared_dir if shared_dir is not None else DEFAULT_SHARED_DIR
    schema = _read_json(base / "model-manifest.schema.json")
    jsonschema.validate(instance=manifest, schema=schema)
