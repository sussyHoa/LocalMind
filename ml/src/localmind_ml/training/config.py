"""Typed QLoRA training configuration loaded from YAML."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class QloraTrainConfig(BaseModel):
    """Typed hyperparameters and paths for QLoRA fine-tuning."""

    base_model_id: str = Field(min_length=1)
    model_output_name: str = Field(min_length=1)

    train_jsonl: str
    val_jsonl: str
    dataset_manifest: str
    output_dir: str
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment: str = "localmind-qlora"

    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"

    lora_r: int = Field(ge=1)
    lora_alpha: int = Field(ge=1)
    lora_dropout: float = Field(ge=0.0, le=0.5)
    target_modules: str | list[str] = "all-linear"

    max_seq_length: int = Field(ge=256)
    per_device_train_batch_size: int = Field(ge=1)
    gradient_accumulation_steps: int = Field(ge=1)
    learning_rate: float = Field(gt=0.0)
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = Field(ge=0.0, le=0.5)
    num_train_epochs: int = Field(ge=1)
    bf16: bool = True
    gradient_checkpointing: bool = True
    logging_steps: int = Field(ge=1)
    save_strategy: str = "epoch"
    seed: int = 42


def load_train_config(path: Path) -> QloraTrainConfig:
    """Parse and validate a QLoRA YAML configuration file."""
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return QloraTrainConfig.model_validate(raw)
