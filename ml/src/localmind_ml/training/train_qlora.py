"""QLoRA 4-bit SFT runner for LocalMind (Transformers v5-compatible, lazy GPU imports)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from localmind_ml.data.schema import RagExample
from localmind_ml.training.config import QloraTrainConfig
from localmind_ml.training.formatting import filter_overlength_examples, format_sft_example


def _load_jsonl_examples(path: Path) -> list[RagExample]:
    examples: list[RagExample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                examples.append(RagExample.model_validate_json(line))
    return examples


def _approx_token_count(item: dict[str, Any]) -> int:
    total_chars = sum(len(m["content"]) for m in item["messages"])
    return max(1, total_chars // 3)


def count_chat_tokens(tokenizer: Any, item: dict[str, Any]) -> int:
    """Count exact token length across both Transformers v4 (list[int]) and v5 (BatchEncoding/dict)."""
    rendered = tokenizer.apply_chat_template(
        item["messages"], tokenize=True, add_generation_prompt=False
    )
    if isinstance(rendered, Mapping) and "input_ids" in rendered:
        ids = rendered["input_ids"]
    elif hasattr(rendered, "input_ids"):
        ids = rendered.input_ids
    else:
        ids = rendered
    if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
        return len(ids[0])
    return len(ids)


def to_prompt_completion(item: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Split {messages: [..., assistant]} into TRL prompt/completion format for exact loss masking."""
    messages = item["messages"]
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError("SFT example must end with an assistant message")
    return {"prompt": messages[:-1], "completion": [messages[-1]]}


def build_sft_kwargs(config: QloraTrainConfig, output_dir: Path) -> dict[str, Any]:
    """Build Transformers v5 / TRL SFTConfig kwargs (warmup_steps accepts float ratio)."""
    return {
        "output_dir": str(output_dir),
        "max_length": config.max_seq_length,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "lr_scheduler_type": config.lr_scheduler_type,
        "warmup_steps": config.warmup_ratio,
        "num_train_epochs": config.num_train_epochs,
        "bf16": config.bf16,
        "gradient_checkpointing": config.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "eval_strategy": "epoch",
        "logging_steps": config.logging_steps,
        "save_strategy": config.save_strategy,
        "seed": config.seed,
        "completion_only_loss": True,
        "report_to": "none",
    }


def _git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return proc.stdout.strip()
    except Exception:
        return "unknown"


def run_qlora_training(config: QloraTrainConfig, dry_run: bool = False) -> dict[str, Any]:
    """Validate dataset and run (or dry-run) 4-bit QLoRA training with MLflow tracking."""
    train_path = Path(config.train_jsonl)
    val_path = Path(config.val_jsonl)
    manifest_path = Path(config.dataset_manifest)

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"Training files missing: {train_path}, {val_path}")

    dataset_sha = ""
    if manifest_path.exists():
        dataset_sha = json.loads(manifest_path.read_text(encoding="utf-8")).get("snapshot_sha256", "")

    config_sha = hashlib.sha256(
        json.dumps(config.model_dump(), sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]

    train_examples = _load_jsonl_examples(train_path)
    val_examples = _load_jsonl_examples(val_path)
    train_fmt = [format_sft_example(ex) for ex in train_examples]
    val_fmt = [format_sft_example(ex) for ex in val_examples]

    if dry_run:
        train_kept, train_dropped = filter_overlength_examples(
            train_fmt, _approx_token_count, config.max_seq_length
        )
        val_kept, val_dropped = filter_overlength_examples(
            val_fmt, _approx_token_count, config.max_seq_length
        )
        return {
            "dry_run": True,
            "base_model_id": config.base_model_id,
            "dataset_sha256": dataset_sha,
            "config_sha256": config_sha,
            "train_kept": len(train_kept),
            "train_dropped": train_dropped,
            "val_kept": len(val_kept),
            "val_dropped": val_dropped,
        }

    # Lazy-import CUDA / training stack only during real GPU runs
    import mlflow
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not available. Install CUDA PyTorch and run with `uv run --no-sync` (see ml/README.md)."
        )

    torch.manual_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_kept, train_dropped = filter_overlength_examples(
        train_fmt, lambda item: count_chat_tokens(tokenizer, item), config.max_seq_length
    )
    val_kept, val_dropped = filter_overlength_examples(
        val_fmt, lambda item: count_chat_tokens(tokenizer, item), config.max_seq_length
    )
    if not train_kept:
        raise ValueError("All training examples exceeded max_seq_length; nothing to train.")

    compute_dtype = torch.bfloat16 if config.bnb_4bit_compute_dtype == "bfloat16" else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config.load_in_4bit,
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model_id,
        quantization_config=bnb_config,
        device_map={"": 0},
        use_kernels=False,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=config.gradient_checkpointing)

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    train_ds = Dataset.from_list([to_prompt_completion(x) for x in train_kept])
    val_ds = Dataset.from_list([to_prompt_completion(x) for x in val_kept])

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sft_args = SFTConfig(**build_sft_kwargs(config, output_dir))

    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment)
    with mlflow.start_run(run_name=config.model_output_name) as run:
        mlflow.log_params(
            {
                "base_model_id": config.base_model_id,
                "dataset_sha256": dataset_sha,
                "config_sha256": config_sha,
                "git_sha": _git_sha(),
                "lora_r": config.lora_r,
                "lora_alpha": config.lora_alpha,
                "max_seq_length": config.max_seq_length,
                "learning_rate": config.learning_rate,
                "epochs": config.num_train_epochs,
                "train_kept": len(train_kept),
                "train_dropped": train_dropped,
                "val_kept": len(val_kept),
                "val_dropped": val_dropped,
                "seed": config.seed,
            }
        )
        trainer = SFTTrainer(
            model=model,
            args=sft_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
            peft_config=lora_config,
        )
        train_result = trainer.train()
        eval_metrics = trainer.evaluate()
        trainer.model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        mlflow.log_metric("train_loss", float(train_result.training_loss))
        if "eval_loss" in eval_metrics:
            mlflow.log_metric("eval_loss", float(eval_metrics["eval_loss"]))
        return {
            "dry_run": False,
            "run_id": run.info.run_id,
            "adapter_dir": str(output_dir),
            "train_loss": float(train_result.training_loss),
            "eval_loss": float(eval_metrics["eval_loss"]) if "eval_loss" in eval_metrics else None,
            "train_kept": len(train_kept),
            "train_dropped": train_dropped,
        }
