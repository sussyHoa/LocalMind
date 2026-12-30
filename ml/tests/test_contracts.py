from pathlib import Path
import pytest
from jsonschema import ValidationError

from localmind_ml.contracts import (
    load_chunking_config,
    load_prompt_templates,
    validate_manifest,
)

SHARED_DIR = Path(__file__).resolve().parents[2] / "shared"


def test_chunking_config_pins_spec_values():
    cfg = load_chunking_config(SHARED_DIR)
    assert cfg["chunk_size_chars"] == 1000
    assert cfg["chunk_overlap_chars"] == 160


def test_prompt_templates_include_bilingual_and_think_controls():
    tpl = load_prompt_templates(SHARED_DIR)
    assert set(tpl["rag_system"].keys()) >= {"vi", "en", "auto"}
    assert tpl["think_control"]["on"] == "/think"
    assert tpl["think_control"]["off"] == "/no_think"


def test_validate_manifest_rejects_bad_sha256():
    bad = {
        "schema_version": 1,
        "models": [
            {
                "model_id": "localmind-qwen3-1.7b-rag-v1-q4km",
                "role": "llm",
                "tier": 2,
                "quantization": "Q4_K_M",
                "size_bytes": 1100000000,
                "sha256": "not-a-valid-sha",
                "min_ram_mb": 6144,
                "default_ctx": 4096,
                "prompt_template_version": "1.0",
                "download_url": "https://example.com/model.gguf",
            }
        ],
    }
    with pytest.raises(ValidationError):
        validate_manifest(bad, SHARED_DIR)


def test_validate_manifest_accepts_valid_llm_and_embedder():
    valid = {
        "schema_version": 1,
        "models": [
            {
                "model_id": "localmind-qwen3-1.7b-rag-v1-q4km",
                "role": "llm",
                "tier": 2,
                "quantization": "Q4_K_M",
                "size_bytes": 1100000000,
                "sha256": "a" * 64,
                "min_ram_mb": 6144,
                "default_ctx": 4096,
                "prompt_template_version": "1.0",
                "download_url": "local://usb-import",
            },
            {
                "model_id": "multilingual-e5-small-int8-onnx",
                "role": "embedder",
                "tier": None,
                "quantization": "INT8",
                "size_bytes": 120000000,
                "sha256": "b" * 64,
                "min_ram_mb": 6144,
                "default_ctx": 512,
                "prompt_template_version": "1.0",
                "download_url": "https://huggingface.co/example/e5.onnx",
            },
        ],
    }
    validate_manifest(valid, SHARED_DIR)
