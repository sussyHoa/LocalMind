import hashlib
from pathlib import Path

from localmind_ml.export.gguf import build_gguf_commands, compute_sha256
from localmind_ml.export.manifest import upsert_manifest_entry

SHARED_DIR = Path(__file__).resolve().parents[2] / "shared"


def test_compute_sha256_matches_hashlib(tmp_path: Path):
    f = tmp_path / "dummy.gguf"
    payload = b"GGUF" + b"\x01\x02" * 50000
    f.write_bytes(payload)
    assert compute_sha256(f, chunk_size=4096) == hashlib.sha256(payload).hexdigest()


def test_build_gguf_commands_constructs_convert_and_quantize(tmp_path: Path):
    cmds = build_gguf_commands(
        merged_dir=tmp_path / "merged",
        f16_gguf=tmp_path / "model-f16.gguf",
        quant_gguf=tmp_path / "model-q4km.gguf",
        llama_cpp_dir=tmp_path / "llama.cpp",
        quant_type="Q4_K_M",
    )
    assert len(cmds) == 2
    assert any("convert_hf_to_gguf.py" in part for part in cmds[0])
    assert any("llama-quantize" in part for part in cmds[1])
    assert "Q4_K_M" in cmds[1]


def test_upsert_manifest_preserves_base_rollback_entry(tmp_path: Path):
    manifest_path = tmp_path / "model-manifest.json"
    base_entry = {
        "model_id": "qwen3-1.7b-base-q4km",
        "role": "llm",
        "tier": 2,
        "quantization": "Q4_K_M",
        "size_bytes": 1100000000,
        "sha256": "a" * 64,
        "min_ram_mb": 6144,
        "default_ctx": 4096,
        "prompt_template_version": "1.0",
        "download_url": "https://huggingface.co/example/base.gguf",
    }
    ft_entry = {
        **base_entry,
        "model_id": "localmind-qwen3-1.7b-rag-v1-q4km",
        "sha256": "b" * 64,
        "download_url": "local://usb-import",
    }
    upsert_manifest_entry(manifest_path, base_entry, SHARED_DIR)
    final = upsert_manifest_entry(manifest_path, ft_entry, SHARED_DIR)
    ids = [m["model_id"] for m in final["models"]]
    assert ids == ["qwen3-1.7b-base-q4km", "localmind-qwen3-1.7b-rag-v1-q4km"]


def test_upsert_manifest_rejects_mutating_existing_model_sha_by_default(tmp_path: Path):
    import pytest

    manifest_path = tmp_path / "model-manifest.json"
    entry = {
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
    }
    upsert_manifest_entry(manifest_path, entry, SHARED_DIR)
    mutated = {**entry, "sha256": "c" * 64}
    with pytest.raises(ValueError, match="immutable"):
        upsert_manifest_entry(manifest_path, mutated, SHARED_DIR)
    # Explicit overwrite allowed when intentional
    overwritten = upsert_manifest_entry(manifest_path, mutated, SHARED_DIR, allow_overwrite=True)
    assert overwritten["models"][0]["sha256"] == "c" * 64

