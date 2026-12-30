from pathlib import Path

from localmind_ml.data.schema import RagExample
from localmind_ml.training.config import load_train_config
from localmind_ml.training.formatting import filter_overlength_examples, format_sft_example
from localmind_ml.training.train_qlora import run_qlora_training

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "qwen3_1_7b_qlora.yaml"
SHARED_DIR = Path(__file__).resolve().parents[2] / "shared"


def test_qlora_config_pins_rtx4060_spec_values():
    cfg = load_train_config(CONFIG_PATH)
    assert cfg.base_model_id == "Qwen/Qwen3-1.7B"
    assert cfg.lora_r == 16
    assert cfg.lora_alpha == 32
    assert cfg.lora_dropout == 0.05
    assert cfg.max_seq_length == 2048
    assert cfg.per_device_train_batch_size == 1
    assert cfg.gradient_accumulation_steps == 16
    assert cfg.learning_rate == 2e-4
    assert cfg.seed == 42


def test_format_sft_example_includes_system_user_assistant():
    ex = RagExample(
        example_id="ex-1",
        source_doc_id="doc-1",
        slice_name="vi_qa",
        language="vi",
        query="Thời hạn bảo hành?",
        chunks=[{"source_name": "hd.pdf", "content_raw": "Bảo hành 24 tháng.", "page_number": 2}],
        reference_answer="24 tháng [Nguồn #1].",
        expected_citations=[1],
        is_unanswerable=False,
        thinking=False,
    )
    formatted = format_sft_example(ex, shared_dir=SHARED_DIR)
    roles = [m["role"] for m in formatted["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert "[Nguồn #1 | hd.pdf | trang 2]" in formatted["messages"][1]["content"]
    assert formatted["messages"][2]["content"] == "24 tháng [Nguồn #1]."


def test_filter_overlength_never_silently_truncates_target_answer():
    short = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok [Nguồn #1]"}]}
    too_long = {
        "messages": [
            {"role": "user", "content": "x " * 2200},
            {"role": "assistant", "content": "ok [Nguồn #4]"},
        ]
    }
    kept, dropped = filter_overlength_examples(
        [short, too_long],
        token_counter=lambda m: sum(len(x["content"].split()) for x in m["messages"]),
        max_seq_length=2048,
    )
    assert len(kept) == 1
    assert dropped == 1


def test_run_qlora_training_dry_run_validates_without_gpu(tmp_path: Path):
    import json

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    sample = {
        "example_id": "ex-1",
        "source_doc_id": "doc-1",
        "slice_name": "vi_qa",
        "language": "vi",
        "query": "Hỏi?",
        "chunks": [{"source_name": "a.txt", "content_raw": "Nội dung.", "page_number": 1}],
        "reference_answer": "Đáp [Nguồn #1].",
        "expected_citations": [1],
        "is_unanswerable": False,
        "thinking": False,
    }
    (data_dir / "train.jsonl").write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    (data_dir / "val.jsonl").write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    (data_dir / "dataset_manifest.json").write_text(
        json.dumps({"snapshot_sha256": "c" * 64}), encoding="utf-8"
    )

    cfg = load_train_config(CONFIG_PATH).model_copy(
        update={
            "train_jsonl": str(data_dir / "train.jsonl"),
            "val_jsonl": str(data_dir / "val.jsonl"),
            "dataset_manifest": str(data_dir / "dataset_manifest.json"),
            "output_dir": str(tmp_path / "out"),
            "mlflow_tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        }
    )
    result = run_qlora_training(cfg, dry_run=True)
    assert result["dry_run"] is True
    assert result["train_kept"] == 1
    assert result["train_dropped"] == 0


def test_count_chat_tokens_handles_transformers_v5_batch_encoding():
    from localmind_ml.training.train_qlora import count_chat_tokens

    class _MockTokenizerV5:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
            return {"input_ids": [1, 2, 3, 4, 5, 6, 7], "attention_mask": [1] * 7}

    class _MockTokenizerList:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
            return [1, 2, 3, 4]

    item = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}
    assert count_chat_tokens(_MockTokenizerV5(), item) == 7
    assert count_chat_tokens(_MockTokenizerList(), item) == 4


def test_build_sft_kwargs_uses_transformers_v5_api():
    from localmind_ml.training.train_qlora import build_sft_kwargs, to_prompt_completion

    cfg = load_train_config(CONFIG_PATH)
    kwargs = build_sft_kwargs(cfg, Path("out"))
    assert "warmup_ratio" not in kwargs
    assert kwargs["warmup_steps"] == cfg.warmup_ratio
    assert kwargs["eval_strategy"] == "epoch"
    assert kwargs["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert kwargs["completion_only_loss"] is True

    row = to_prompt_completion(
        {
            "messages": [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "U"},
                {"role": "assistant", "content": "A [Nguồn #1]."},
            ]
        }
    )
    assert [m["role"] for m in row["prompt"]] == ["system", "user"]
    assert row["completion"] == [{"role": "assistant", "content": "A [Nguồn #1]."}]


def test_qlora_v2_config_pins_balanced_training_values():
    v2_path = Path(__file__).resolve().parents[1] / "configs" / "qwen3_1_7b_qlora_v2.yaml"
    cfg = load_train_config(v2_path)
    assert cfg.model_output_name == "localmind-qwen3-1.7b-rag-v2"
    assert cfg.train_jsonl == "data/processed/train_v2.jsonl"
    assert cfg.dataset_manifest == "data/processed/dataset_manifest_v2.json"
    assert cfg.output_dir == "artifacts/lora/localmind-qwen3-1.7b-rag-v2"
    assert cfg.learning_rate == 1.5e-4
    assert cfg.num_train_epochs == 2
    assert cfg.seed == 42



def test_format_sft_example_rejects_clipped_citation():
    import pytest

    ex = RagExample(
        example_id="ex-clip",
        source_doc_id="doc-1",
        slice_name="vi_qa",
        language="vi",
        query="Hỏi?",
        chunks=[{"source_name": f"d{i}.txt", "content_raw": "A" * 900, "page_number": 1} for i in range(6)],
        reference_answer="Đáp án [Nguồn #6].",
        expected_citations=[6],
        is_unanswerable=False,
    )
    with pytest.raises(ValueError, match="citation"):
        format_sft_example(ex, shared_dir=SHARED_DIR)

