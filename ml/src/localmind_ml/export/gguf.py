"""Streaming SHA-256 hashing and LoRA merge -> GGUF Q4_K_M exporter."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any


def compute_sha256(path: Path, chunk_size: int = 1_048_576) -> str:
    """Compute lowercase hex SHA-256 digest of a file using streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_llama_quantize(llama_cpp_dir: Path) -> Path:
    """Locate llama-quantize executable across Windows prebuilt, CMake Release, and POSIX layouts."""
    candidates = [
        llama_cpp_dir / "llama-quantize.exe",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-quantize.exe",
        llama_cpp_dir / "build" / "bin" / "llama-quantize.exe",
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "llama-quantize",
    ]
    for path in candidates:
        if path.exists():
            return path
    return llama_cpp_dir / "build" / "bin" / "Release" / "llama-quantize.exe"


def build_gguf_commands(
    merged_dir: Path,
    f16_gguf: Path,
    quant_gguf: Path,
    llama_cpp_dir: Path,
    quant_type: str = "Q4_K_M",
) -> list[list[str]]:
    """Build llama.cpp conversion (HF -> F16 GGUF) and quantization commands."""
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantize_bin = resolve_llama_quantize(llama_cpp_dir)
    return [
        [
            sys.executable,
            str(convert_script),
            str(merged_dir),
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
        ],
        [
            str(quantize_bin),
            str(f16_gguf),
            str(quant_gguf),
            quant_type,
        ],
    ]


def merge_and_export_gguf(
    base_model_id: str,
    adapter_dir: Path,
    output_dir: Path,
    llama_cpp_dir: Path,
    quant_type: str = "Q4_K_M",
    output_name: str = "localmind-qwen3-1.7b-rag-v1-q4km",
) -> dict[str, Any]:
    """Validate llama.cpp tools, merge LoRA into BF16 base weights, convert to GGUF, quantize, and hash."""
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantize_bin = resolve_llama_quantize(llama_cpp_dir)
    if not convert_script.exists():
        raise FileNotFoundError(f"Missing llama.cpp converter script: {convert_script}")
    if not quantize_bin.exists():
        raise FileNotFoundError(f"Missing llama-quantize binary in {llama_cpp_dir}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = output_dir / f"{output_name}-merged"
    f16_gguf = output_dir / f"{output_name}-f16.gguf"
    quant_gguf = output_dir / f"{output_name}.gguf"

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        use_kernels=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    commands = build_gguf_commands(merged_dir, f16_gguf, quant_gguf, llama_cpp_dir, quant_type)
    for cmd in commands:
        subprocess.run(cmd, check=True)

    return {
        "gguf_path": str(quant_gguf),
        "size_bytes": quant_gguf.stat().st_size,
        "sha256": compute_sha256(quant_gguf),
        "quantization": quant_type,
    }
