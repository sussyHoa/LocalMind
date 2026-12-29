# Plan 1: LocalMind ML Pipeline (`ml/`) & Shared Contracts (`shared/`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the `shared/` cross-platform contracts and the complete, reproducible `ml/` pipeline on the local RTX 4060 8 GB laptop to construct a ~2,000-example free bilingual VI/EN Grounded RAG dataset, fine-tune `Qwen/Qwen3-1.7B` with 4-bit QLoRA into `LocalMind-1.7B`, export a SHA-256-verified `GGUF Q4_K_M` artifact, and prove quality gains over base `Qwen3-1.7B` via MLflow and fail-closed promotion gates.

**Architecture:** Split into `shared/` (JSON schemas, prompt templates, chunking rules, and golden test fixtures shared identically by Python `ml/` and later Kotlin `app/`) and `ml/` (a `uv`-managed Python 3.12 package `localmind_ml` cleanly decomposed into `contracts`, `text_processing`, `prompts`, `data`, `eval`, `training`, `export`, and `cli`). Every module has deterministic CPU-runnable `pytest` tests; GPU-heavy operations (`train-qlora`, `export-gguf`, `eval-gguf`) are isolated behind typed configs and CLI commands.

**Tech Stack:** Python 3.12 (`uv`), PyTorch CUDA 12.x (RTX 4060 Laptop 8 GB VRAM), `transformers`, `peft`, `bitsandbytes`, `trl`, `datasets`, `mlflow` (local SQLite store), `pydantic`, `jsonschema`, `pyyaml`, `pytest`, and `llama.cpp` (`convert_hf_to_gguf.py`, `llama-quantize`, `llama-bench`).

**Spec:** [2026-12-29-localmind-offline-android-ai-design.md](file:///d:/project%20AI/docs/superpowers/specs/2026-12-29-localmind-offline-android-ai-design.md)

*(Scope note: Per `writing-plans` Scope Check, the project is split into two independent subsystem plans: **Plan 1 (`ml/` & `shared/`)** delivers the self-trained `LocalMind-1.7B` GGUF artifact + MLflow evidence first; **Plan 2 (`app/` Native Android + `llama.cpp` JNI + Hybrid RAG + Compose UI + OPPO Find X9 QA)** will be authored next once Plan 1 completes and JDK 17 / Android SDK+NDK are installed.)*

## Global Constraints

- **Python & Package Manager:** Python `3.12` (`.python-version` = `3.12`, already installed in `uv` as `cpython-3.12.14`) managed exclusively via `uv` (`ml/pyproject.toml` + `ml/uv.lock`).
- **Hardware Target:** Windows 11 + NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA driver 596.49 / CUDA 13.2).
- **100% Free Local/Open Data Policy:** Zero paid external LLM APIs anywhere in dataset creation or evaluation; use open public datasets + deterministic formatting + optional local RTX 4060 generation only.
- **Chunking & Vietnamese Normalization Contract:** `chunk_size_chars = 1000`, `chunk_overlap_chars = 160`, Vietnamese normalization = lowercase + Unicode NFD diacritic stripping + explicit `đ`/`Đ` → `d`.
- **Grounded Citation Contract:** `[Nguồn #i]` (VI) or `[Source #i]` (EN), 1-indexed within retrieved chunks (`1..K`).
- **Dataset Contract:** 1,500–3,000 examples across 4 slices (`vi_qa` ~45%, `en_qa` ~20%, `cross_lingual` ~15%, `abstention` ~20%), strict group split by `source_doc_id` (80/10/10, zero overlap), PII-scrubbed, SHA-256 dataset snapshot logged in MLflow.
- **QLoRA Recipe:** Base `Qwen/Qwen3-1.7B`, 4-bit NF4 double quantization (`bnb_4bit_compute_dtype=bfloat16`), `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules="all-linear"`, `gradient_checkpointing=True`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `max_seq_length=2048`, cosine LR `2e-4`, seed `42`, assistant-only loss masking, `/no_think` RAG + 10–15% `/think` replay.
- **Promotion Gates (Fail-Closed vs Base `Qwen3-1.7B`):** `citation_format_valid >= 0.90` (or `>= +0.15` over base), `abstention_accuracy >= 0.85` and `>= base`, `language_compliance >= 0.95` (`< 1%` CJK leakage), no slice `answer_faithfulness_f1` regression `> 0.01`, `artifact_size_mb` and PC `eval_decode_tps` within `±5%` of base `Q4_K_M`.
- **CPU-Runnable Unit Tests:** All `pytest` tests in `ml/tests/` MUST run offline on CPU in seconds without downloading models or requiring GPU VRAM.

## Review Focus

1. **Vietnamese `đ`/`Đ` & NFC/NFD Unicode normalization mismatch:** `đ` does not decompose under NFD; normalization must map `đ`/`Đ` → `d` and produce identical outputs for NFC and NFD inputs (pinned in Task 2).
2. **Out-of-bounds hallucinated citation indices (`[Nguồn #5]` when only 3 chunks exist):** Citation validator must reject any index `< 1` or `> num_chunks`, not just check regex syntax (pinned in Task 4).
3. **Subtle CJK / Chinese character leakage in Vietnamese answers:** Language compliance must fail when CJK Unified Ideographs (`\u4e00-\u9fff`) exceed 1% of characters or appear as stray words in VI/EN responses (pinned in Task 4).
4. **Document-level train/val/test leakage:** Splitting by row leaks passages from the same document across splits; `group_split_by_doc_id` must enforce empty intersection of `source_doc_id` sets across train, val, and test (pinned in Task 3).
5. **Silent answer truncation at `max_seq_length=2048`:** Oversized SFT examples must be rejected/filtered (counted and logged) rather than silently truncating the assistant's target answer or final citations (pinned in Task 5).

## File Structure

- `.gitignore` — ignore `.venv/`, `ml/mlflow.db`, `ml/mlartifacts/`, `ml/artifacts/`, `ml/data/raw/`, `ml/data/processed/`, `*.gguf`, `*.bin`, `*.safetensors`, `__pycache__/`.
- `shared/model-manifest.schema.json` — JSON Schema Draft 2020-12 for versioned mobile model & embedder manifest entries.
- `shared/prompt-templates.json` — VI/EN/Auto system & RAG user prompt templates + Qwen3 `/think` & `/no_think` control markers.
- `shared/chunking-config.json` — pinned chunk size (`1000`), overlap (`160`), separator hierarchy, and normalization rules.
- `shared/golden-fixtures.json` — cross-language parity fixtures (Vietnamese normalization, chunking splits, prompt rendering) tested by both `ml/` and later `app/`.
- `ml/.python-version` & `ml/pyproject.toml` — `uv` project pinned to Python 3.12 with core, train, and dev dependency groups.
- `ml/src/localmind_ml/contracts.py` — loaders & schema validators for `shared/` contracts.
- `ml/src/localmind_ml/text_processing.py` — `normalize_vietnamese` and recursive `chunk_document`.
- `ml/src/localmind_ml/prompts.py` — `build_rag_messages` and context token-budget clipping.
- `ml/src/localmind_ml/data/schema.py` & `ml/src/localmind_ml/data/builder.py` — `RagExample`, PII scanner, `group_split_by_doc_id`, and bilingual 4-slice SFT dataset builder + SHA-256 snapshotter.
- `ml/src/localmind_ml/eval/metrics.py`, `gates.py`, `mlflow_logger.py` — deterministic RAG scorers, fail-closed promotion gate checker, and local SQLite MLflow logger.
- `ml/configs/qwen3_1_7b_qlora.yaml` & `ml/src/localmind_ml/training/{config.py,formatting.py,train_qlora.py}` — typed QLoRA config, SFT message formatter with overlength guard, and RTX 4060 TRL/PEFT training runner.
- `ml/src/localmind_ml/export/{gguf.py,manifest.py}` — streaming SHA-256, adapter merge + `llama.cpp` GGUF `Q4_K_M` command runner, and immutable versioned `model-manifest.json` exporter.
- `ml/src/localmind_ml/cli.py` & `ml/README.md` — unified `localmind-ml` CLI entrypoint + RTX 4060 end-to-end execution guide.

---

### Task 1: Shared Contracts, Golden Fixtures & `ml/` Project Scaffold

**Files:**
- Create: `.gitignore`
- Create: `shared/model-manifest.schema.json`
- Create: `shared/prompt-templates.json`
- Create: `shared/chunking-config.json`
- Create: `shared/golden-fixtures.json`
- Create: `ml/.python-version`
- Create: `ml/pyproject.toml`
- Create: `ml/src/localmind_ml/__init__.py`
- Create: `ml/src/localmind_ml/contracts.py`
- Test: `ml/tests/test_contracts.py`

**Interfaces:**
- Consumes: `shared/*.json` files relative to repo root.
- Produces:
  - `load_chunking_config(shared_dir: Path) -> dict[str, Any]`
  - `load_prompt_templates(shared_dir: Path) -> dict[str, Any]`
  - `validate_manifest(manifest: dict[str, Any], shared_dir: Path) -> None` (raises `jsonschema.ValidationError` on invalid schema, non-64-hex `sha256`, or invalid `tier`).

- [ ] **Step 1: Scaffold repo `.gitignore`, `shared/*.json` contracts, and `ml/` `uv` package**

Create `.gitignore`, `ml/.python-version` (`3.12`), `ml/pyproject.toml` (package `localmind-ml`, `requires-python = ">=3.12,<3.13"`, core deps `pydantic>=2.9`, `jsonschema>=4.23`, `pyyaml>=6.0`, `mlflow>=2.17`, `datasets>=3.0`, optional `[train]` deps `torch`, `transformers>=4.51`, `peft>=0.15`, `bitsandbytes>=0.45`, `trl>=0.16`, `accelerate>=1.5`, dev deps `pytest>=8.3`), and populate `shared/model-manifest.schema.json`, `shared/prompt-templates.json`, `shared/chunking-config.json` (`chunk_size_chars: 1000`, `chunk_overlap_chars: 160`, separators `["\n## ", "\n# ", "\n\n", "\n", ". ", " "]`), and `shared/golden-fixtures.json`.
Run: `uv --directory "d:\project AI\ml" sync --extra dev`
Expected: Virtual environment created on Python 3.12 and `pytest` installed cleanly.

- [ ] **Step 2: Write the failing contract tests**

```python
# ml/tests/test_contracts.py
from pathlib import Path
import pytest
from jsonschema import ValidationError
from localmind_ml.contracts import load_chunking_config, load_prompt_templates, validate_manifest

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
        "models": [{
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
        }],
    }
    with pytest.raises(ValidationError):
        validate_manifest(bad, SHARED_DIR)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_contracts.py -v`
Expected: FAIL (`ModuleNotFoundError` / `ImportError` for `localmind_ml.contracts`).

- [ ] **Step 4: Implement `ml/src/localmind_ml/contracts.py`**

Implement `load_chunking_config`, `load_prompt_templates`, and `validate_manifest` using `json` and `jsonschema.validate` against `shared/model-manifest.schema.json` (which enforces `^[a-f0-9]{64}$` on `sha256`, `tier` in `[1, 2, 3]` or `null` for embedder, and `role` in `["llm", "embedder"]`).

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_contracts.py -v`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add .gitignore shared/ ml/.python-version ml/pyproject.toml ml/uv.lock ml/src/localmind_ml/__init__.py ml/src/localmind_ml/contracts.py ml/tests/test_contracts.py
git commit -m "feat(ml): scaffold shared contracts and Python 3.12 uv package"
```

---

### Task 2: Vietnamese Normalizer, Shared Chunker & Grounded Prompt Builder

**Files:**
- Create: `ml/src/localmind_ml/text_processing.py`
- Create: `ml/src/localmind_ml/prompts.py`
- Test: `ml/tests/test_text_processing.py`
- Test: `ml/tests/test_prompts.py`

**Interfaces:**
- Consumes: `load_chunking_config`, `load_prompt_templates` from `localmind_ml.contracts`.
- Produces:
  - `Chunk(chunk_id: str, document_id: str, source_name: str, chunk_index: int, content_raw: str, content_normalized: str, page_number: int | None = None, heading_path: str | None = None)` (frozen dataclass)
  - `normalize_vietnamese(text: str) -> str`
  - `chunk_document(text: str, source_name: str, document_id: str, page_number: int | None = None, heading_path: str | None = None, shared_dir: Path | None = None) -> list[Chunk]`
  - `build_rag_messages(query: str, chunks: list[Chunk], language: Literal["vi", "en", "auto"], thinking: bool = False, max_context_chars: int = 4400, shared_dir: Path | None = None) -> list[dict[str, str]]`

- [ ] **Step 1: Write failing tests (including Review Focus #1 — `đ`/`Đ` & NFC/NFD parity)**

```python
# ml/tests/test_text_processing.py
import unicodedata
from localmind_ml.text_processing import normalize_vietnamese, chunk_document

def test_normalize_vietnamese_handles_d_stroke_and_nfc_nfd_parity():
    nfc = unicodedata.normalize("NFC", "Đồng Nai — Điện thoại OPPO Find X9 Đẹp!")
    nfd = unicodedata.normalize("NFD", "Đồng Nai — Điện thoại OPPO Find X9 Đẹp!")
    assert normalize_vietnamese(nfc) == "dong nai — dien thoai oppo find x9 dep!"
    assert normalize_vietnamese(nfc) == normalize_vietnamese(nfd)

def test_chunk_document_respects_size_and_overlap():
    text = "\n\n".join([f"Đoạn số {i}: " + ("nội dung mẫu " * 25) for i in range(6)])
    chunks = chunk_document(text, source_name="hop_dong.pdf", document_id="doc-1", page_number=4)
    assert len(chunks) >= 2
    assert all(len(c.content_raw) <= 1000 for c in chunks)
    assert all(c.page_number == 4 and c.source_name == "hop_dong.pdf" for c in chunks)
    assert chunks[0].content_raw[-80:].strip() in chunks[1].content_raw
```

```python
# ml/tests/test_prompts.py
from localmind_ml.text_processing import Chunk
from localmind_ml.prompts import build_rag_messages

def test_build_rag_messages_vi_no_think_formats_citations():
    chunks = [Chunk("c1", "d1", "hop_dong.pdf", 0, "Bảo hành 24 tháng.", "bao hanh 24 thang.", page_number=4)]
    msgs = build_rag_messages("Thời hạn bảo hành?", chunks, language="vi", thinking=False)
    assert msgs[0]["role"] == "system"
    assert "[Nguồn #1 | hop_dong.pdf | trang 4]" in msgs[1]["content"]
    assert "/no_think" in msgs[1]["content"]

def test_build_rag_messages_en_think_on_clips_context_budget():
    chunks = [Chunk(f"c{i}", "d1", "spec.md", i, "A" * 900, "a" * 900) for i in range(6)]
    msgs = build_rag_messages("Summary?", chunks, language="en", thinking=True, max_context_chars=2000)
    assert "[Source #1 | spec.md]" in msgs[1]["content"]
    assert "[Source #4" not in msgs[1]["content"]
    assert "/think" in msgs[1]["content"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_text_processing.py tests/test_prompts.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `text_processing.py` and `prompts.py` + verify golden fixtures**

Implement `normalize_vietnamese` (`text.replace("đ", "d").replace("Đ", "D")` → `unicodedata.normalize("NFD", ...)` → strip `Mn` combining marks → `.lower()` → collapse repeated spaces), recursive `chunk_document` reading `shared/chunking-config.json`, and `build_rag_messages` reading `shared/prompt-templates.json` and appending `/think` or `/no_think`. Add a golden-fixture parity test in `test_text_processing.py` reading `shared/golden-fixtures.json`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_text_processing.py tests/test_prompts.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ml/src/localmind_ml/text_processing.py ml/src/localmind_ml/prompts.py ml/tests/test_text_processing.py ml/tests/test_prompts.py
git commit -m "feat(ml): implement Vietnamese normalizer, shared chunker, and prompt builder"
```

---

### Task 3: Free Bilingual RAG Dataset Builder, Zero-Leakage Group Split & PII Guard

**Files:**
- Create: `ml/src/localmind_ml/data/__init__.py`
- Create: `ml/src/localmind_ml/data/schema.py`
- Create: `ml/src/localmind_ml/data/builder.py`
- Test: `ml/tests/test_dataset_builder.py`

**Interfaces:**
- Consumes: `Chunk` from `localmind_ml.text_processing`.
- Produces:
  - `RagExample(example_id: str, source_doc_id: str, slice_name: Literal["vi_qa","en_qa","cross_lingual","abstention"], language: Literal["vi","en"], query: str, chunks: list[dict[str, Any]], reference_answer: str, expected_citations: list[int], is_unanswerable: bool, thinking: bool = False)` (Pydantic model)
  - `detect_pii(text: str) -> list[str]` (flags emails, VN/intl phone numbers, 12-digit CCCD/ID patterns)
  - `group_split_by_doc_id(examples: list[RagExample], seed: int = 42, ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)) -> dict[Literal["train","val","test"], list[RagExample]]`
  - `build_sft_dataset(examples: list[RagExample], output_dir: Path, seed: int = 42) -> dict[str, Any]` (writes `train.jsonl`, `val.jsonl`, `test.jsonl`, `dataset_manifest.json` with deterministic `snapshot_sha256` and per-slice counts; rejects PII rows)
  - `fetch_and_assemble_free_dataset(output_dir: Path, target_size: int = 2000, seed: int = 42) -> dict[str, Any]` (pulls open Hugging Face QA datasets such as `taidng/UIT-ViQuAD2.0` / `rajpurkar/squad_v2` — which include both answerable and unanswerable questions natively — builds multi-chunk distractor contexts from other documents, formats inline `[Nguồn #i]` / `[Source #i]` citations, and constructs cross-lingual slices deterministically).

- [ ] **Step 1: Write failing tests (including Review Focus #4 — zero document leakage & PII scrub)**

```python
# ml/tests/test_dataset_builder.py
from pathlib import Path
import pytest
from localmind_ml.data.schema import RagExample
from localmind_ml.data.builder import detect_pii, group_split_by_doc_id, build_sft_dataset

def _make_example(idx: int, doc_id: str, slice_name: str = "vi_qa", text: str = "Nội dung an toàn"):
    return RagExample(
        example_id=f"ex-{idx}",
        source_doc_id=doc_id,
        slice_name=slice_name,
        language="en" if slice_name == "en_qa" else "vi",
        query="Câu hỏi mẫu?",
        chunks=[{"source_name": f"{doc_id}.md", "content_raw": text, "page_number": 1}],
        reference_answer="Câu trả lời mẫu [Nguồn #1]." if slice_name != "abstention" else "Tài liệu không chứa thông tin để trả lời câu hỏi này.",
        expected_citations=[1] if slice_name != "abstention" else [],
        is_unanswerable=(slice_name == "abstention"),
    )

def test_group_split_guarantees_zero_doc_id_leakage():
    examples = [_make_example(i, f"doc-{i // 3}") for i in range(60)]
    splits = group_split_by_doc_id(examples, seed=42)
    train_docs = {e.source_doc_id for e in splits["train"]}
    val_docs = {e.source_doc_id for e in splits["val"]}
    test_docs = {e.source_doc_id for e in splits["test"]}
    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 60

def test_detect_pii_flags_email_and_vn_phone():
    hits = detect_pii("Liên hệ hoa@example.com hoặc 0912345678 để xác nhận.")
    assert "email" in hits and "phone" in hits

def test_build_sft_dataset_deterministic_snapshot_and_scrubs_pii(tmp_path: Path):
    examples = [_make_example(i, f"doc-{i}") for i in range(20)]
    examples.append(_make_example(99, "doc-pii", text="Email: leak@test.vn"))
    m1 = build_sft_dataset(examples, tmp_path / "run1", seed=42)
    m2 = build_sft_dataset(examples, tmp_path / "run2", seed=42)
    assert m1["pii_dropped"] == 1
    assert m1["total_examples"] == 20
    assert m1["snapshot_sha256"] == m2["snapshot_sha256"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_dataset_builder.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `data/schema.py` and `data/builder.py`**

Implement `RagExample`, `detect_pii`, `group_split_by_doc_id`, `build_sft_dataset`, and `fetch_and_assemble_free_dataset` (loading open HF datasets with `datasets.load_dataset`, pairing each gold passage with 2–3 distractor chunks from other docs so the model learns true selective `[Nguồn #i]` citation, utilizing native unanswerable questions for the `abstention` slice, and computing a deterministic SHA-256 over the sorted JSONL outputs).

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_dataset_builder.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ml/src/localmind_ml/data/ ml/tests/test_dataset_builder.py
git commit -m "feat(ml): add bilingual RAG dataset builder with zero-leakage split and PII scrub"
```

---

### Task 4: Deterministic Bilingual RAG Evaluator, Fail-Closed Promotion Gate & MLflow Logger

**Files:**
- Create: `ml/src/localmind_ml/eval/__init__.py`
- Create: `ml/src/localmind_ml/eval/metrics.py`
- Create: `ml/src/localmind_ml/eval/gates.py`
- Create: `ml/src/localmind_ml/eval/mlflow_logger.py`
- Test: `ml/tests/test_eval_metrics.py`
- Test: `ml/tests/test_promotion_gates.py`

**Interfaces:**
- Consumes: `normalize_vietnamese` from `localmind_ml.text_processing`.
- Produces:
  - `EvalRecord(example_id: str, slice_name: str, target_lang: Literal["vi","en"], num_chunks: int, is_unanswerable: bool, reference_answer: str, predicted_answer: str)`
  - `EvalSummary(overall: dict[str, float], by_slice: dict[str, dict[str, float]], artifact_size_mb: float, eval_decode_tps: float)`
  - `score_citation_validity(response: str, num_chunks: int, lang: Literal["vi","en"]) -> bool`
  - `score_faithfulness_f1(response: str, reference: str) -> float`
  - `score_abstention(response: str, is_unanswerable: bool) -> bool`
  - `score_language_compliance(response: str, target_lang: Literal["vi","en"]) -> bool`
  - `evaluate_predictions(records: list[EvalRecord], artifact_size_mb: float, eval_decode_tps: float) -> EvalSummary`
  - `check_promotion_gates(candidate: EvalSummary, baseline: EvalSummary) -> GateReport` (`passed: bool`, `failures: list[str]`)
  - `log_eval_to_mlflow(tracking_uri: str, experiment_name: str, run_name: str, params: dict[str, Any], summary: EvalSummary, gate_report: GateReport | None = None, artifacts: list[Path] | None = None) -> str`

- [ ] **Step 1: Write failing tests (including Review Focus #2 out-of-bounds citation & #3 CJK leakage)**

```python
# ml/tests/test_eval_metrics.py
from localmind_ml.eval.metrics import (
    score_citation_validity,
    score_faithfulness_f1,
    score_abstention,
    score_language_compliance,
)

def test_citation_validator_rejects_out_of_bounds_index():
    assert score_citation_validity("Thời hạn là 24 tháng [Nguồn #2].", num_chunks=3, lang="vi") is True
    assert score_citation_validity("Thời hạn là 24 tháng [Nguồn #5].", num_chunks=3, lang="vi") is False
    assert score_citation_validity("Thời hạn là 24 tháng [Nguồn #0].", num_chunks=3, lang="vi") is False
    assert score_citation_validity("Không có trích dẫn nào.", num_chunks=3, lang="vi") is False

def test_language_compliance_rejects_chinese_leakage():
    assert score_language_compliance("Hợp đồng có hiệu lực trong 24 tháng kể từ ngày ký.", "vi") is True
    assert score_language_compliance("Hợp đồng có hiệu lực 因为 24 tháng 的 ngày ký.", "vi") is False

def test_abstention_detection_bilingual():
    assert score_abstention("Tài liệu không cung cấp thông tin về vấn đề này.", is_unanswerable=True) is True
    assert score_abstention("Giá sản phẩm là 500.000đ [Nguồn #1].", is_unanswerable=True) is False
```

```python
# ml/tests/test_promotion_gates.py
from pathlib import Path
from localmind_ml.eval.metrics import EvalSummary
from localmind_ml.eval.gates import check_promotion_gates
from localmind_ml.eval.mlflow_logger import log_eval_to_mlflow

def _summary(cit: float, abst: float, lang: float, f1_vi: float, f1_en: float, size: float = 1100.0, tps: float = 45.0):
    return EvalSummary(
        overall={"citation_format_valid": cit, "abstention_accuracy": abst, "language_compliance": lang, "answer_faithfulness_f1": (f1_vi + f1_en) / 2},
        by_slice={"vi_qa": {"answer_faithfulness_f1": f1_vi}, "en_qa": {"answer_faithfulness_f1": f1_en}},
        artifact_size_mb=size,
        eval_decode_tps=tps,
    )

def test_promotion_gate_passes_valid_improvement_and_fails_slice_regression():
    base = _summary(0.65, 0.72, 0.94, 0.62, 0.68)
    good = _summary(0.92, 0.88, 0.98, 0.71, 0.68)
    bad_en = _summary(0.92, 0.88, 0.98, 0.75, 0.60)  # EN regressed > 0.01
    assert check_promotion_gates(good, base).passed is True
    report = check_promotion_gates(bad_en, base)
    assert report.passed is False and any("en_qa" in f for f in report.failures)

def test_mlflow_logger_writes_sqlite_run(tmp_path: Path):
    db_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    run_id = log_eval_to_mlflow(db_uri, "localmind-eval", "test-run", {"model": "qwen3-1.7b"}, _summary(0.92, 0.88, 0.98, 0.71, 0.68))
    assert len(run_id) > 10
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_eval_metrics.py tests/test_promotion_gates.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `eval/metrics.py`, `eval/gates.py`, and `eval/mlflow_logger.py`**

Implement all scorers cleanly (stripping `<think>...</think>` before scoring visible answers; CJK regex `[\u4e00-\u9fff]` check `< 1%`; citation regex supporting `[Nguồn #i]` and `[Source #i]` validating `1 <= i <= num_chunks`), exact spec fail-closed gates (`citation_format_valid >= 0.90` or `>= base + 0.15`, `abstention_accuracy >= 0.85` and `>= base`, `language_compliance >= 0.95`, per-slice `answer_faithfulness_f1 >= base - 0.01`, size and `eval_decode_tps` within `±5%`), and MLflow SQLite logger.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_eval_metrics.py tests/test_promotion_gates.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ml/src/localmind_ml/eval/ ml/tests/test_eval_metrics.py ml/tests/test_promotion_gates.py
git commit -m "feat(ml): add bilingual RAG evaluator, fail-closed promotion gates, and MLflow logger"
```

---

### Task 5: RTX 4060 QLoRA 4-Bit Training Config, Formatter & Runner

**Files:**
- Create: `ml/configs/qwen3_1_7b_qlora.yaml`
- Create: `ml/src/localmind_ml/training/__init__.py`
- Create: `ml/src/localmind_ml/training/config.py`
- Create: `ml/src/localmind_ml/training/formatting.py`
- Create: `ml/src/localmind_ml/training/train_qlora.py`
- Test: `ml/tests/test_training_pipeline.py`

**Interfaces:**
- Consumes: `RagExample` (`data.schema`), `build_rag_messages` (`prompts`), `load_prompt_templates` (`contracts`).
- Produces:
  - `QloraTrainConfig` (Pydantic model loaded via `load_train_config(path: Path) -> QloraTrainConfig`)
  - `format_sft_example(example: RagExample, shared_dir: Path | None = None) -> dict[str, Any]` (returns `{"messages": [...]}` with system, user, and assistant turns matching `shared/prompt-templates.json`)
  - `filter_overlength_examples(formatted: list[dict[str, Any]], token_counter: Callable[[dict[str, Any]], int], max_seq_length: int = 2048) -> tuple[list[dict[str, Any]], int]`
  - `run_qlora_training(config: QloraTrainConfig, dry_run: bool = False) -> dict[str, Any]` (validates dataset snapshot, configures 4-bit NF4 `BitsAndBytesConfig` + `LoraConfig` + TRL `SFTTrainer` with assistant-only loss masking, logs params/loss/adapter to MLflow; `dry_run=True` runs full config & data checks on CPU without allocating GPU).

- [ ] **Step 1: Write failing tests (including Review Focus #5 — overlength truncation guard)**

```python
# ml/tests/test_training_pipeline.py
from pathlib import Path
from localmind_ml.data.schema import RagExample
from localmind_ml.training.config import load_train_config
from localmind_ml.training.formatting import format_sft_example, filter_overlength_examples

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "qwen3_1_7b_qlora.yaml"

def test_qlora_config_pins_rtx4060_spec_values():
    cfg = load_train_config(CONFIG_PATH)
    assert cfg.base_model_id == "Qwen/Qwen3-1.7B"
    assert cfg.lora_r == 16 and cfg.lora_alpha == 32
    assert cfg.max_seq_length == 2048
    assert cfg.per_device_train_batch_size == 1
    assert cfg.gradient_accumulation_steps == 16
    assert cfg.seed == 42

def test_filter_overlength_never_silently_truncates_target_answer():
    short = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok [Nguồn #1]"}]}
    too_long = {"messages": [{"role": "user", "content": "x " * 2200}, {"role": "assistant", "content": "ok [Nguồn #4]"}]}
    kept, dropped = filter_overlength_examples([short, too_long], token_counter=lambda m: sum(len(x["content"].split()) for x in m["messages"]), max_seq_length=2048)
    assert len(kept) == 1 and dropped == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_training_pipeline.py -v`
Expected: FAIL.

- [ ] **Step 3: Create `configs/qwen3_1_7b_qlora.yaml` and implement `training/{config.py,formatting.py,train_qlora.py}`**

Pin exact spec hyperparameters in `qwen3_1_7b_qlora.yaml` (including `bf16: true`, `gradient_checkpointing: true`, `learning_rate: 2.0e-4`, `lr_scheduler_type: "cosine"`, `num_train_epochs: 2`, `target_modules: "all-linear"`). Lazy-import `torch`/`peft`/`trl`/`bitsandbytes` inside `run_qlora_training` when `dry_run=False` so CPU unit tests never fail when CUDA packages aren't loaded.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_training_pipeline.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ml/configs/qwen3_1_7b_qlora.yaml ml/src/localmind_ml/training/ ml/tests/test_training_pipeline.py
git commit -m "feat(ml): add RTX 4060 QLoRA training pipeline with overlength safety guard"
```

---

### Task 6: Adapter Merge, GGUF `Q4_K_M` Quantization & SHA-256 Manifest Exporter

**Files:**
- Create: `ml/src/localmind_ml/export/__init__.py`
- Create: `ml/src/localmind_ml/export/gguf.py`
- Create: `ml/src/localmind_ml/export/manifest.py`
- Test: `ml/tests/test_export_manifest.py`

**Interfaces:**
- Consumes: `validate_manifest` from `localmind_ml.contracts`.
- Produces:
  - `compute_sha256(path: Path, chunk_size: int = 1_048_576) -> str`
  - `build_gguf_commands(merged_dir: Path, f16_gguf: Path, quant_gguf: Path, llama_cpp_dir: Path, quant_type: str = "Q4_K_M") -> list[list[str]]`
  - `upsert_manifest_entry(manifest_path: Path, entry: dict[str, Any], shared_dir: Path) -> dict[str, Any]` (preserves existing immutable rollback entries like `qwen3-1.7b-base-q4km` while adding/updating `localmind-qwen3-1.7b-rag-v1-q4km` and validating against `shared/model-manifest.schema.json`)
  - `merge_and_export_gguf(base_model_id: str, adapter_dir: Path, output_dir: Path, llama_cpp_dir: Path, quant_type: str = "Q4_K_M") -> dict[str, Any]` (merges LoRA on CPU/offload-safe dtype, converts HF → GGUF F16 → `Q4_K_M`, returns path, `size_bytes`, and `sha256`).

- [ ] **Step 1: Write failing tests**

```python
# ml/tests/test_export_manifest.py
import hashlib
from pathlib import Path
from localmind_ml.export.gguf import compute_sha256, build_gguf_commands
from localmind_ml.export.manifest import upsert_manifest_entry

SHARED_DIR = Path(__file__).resolve().parents[2] / "shared"

def test_compute_sha256_matches_hashlib(tmp_path: Path):
    f = tmp_path / "dummy.gguf"
    payload = b"GGUF" + b"\x01\x02" * 50000
    f.write_bytes(payload)
    assert compute_sha256(f, chunk_size=4096) == hashlib.sha256(payload).hexdigest()

def test_upsert_manifest_preserves_base_rollback_entry(tmp_path: Path):
    manifest_path = tmp_path / "model-manifest.json"
    sha_base = "a" * 64
    sha_ft = "b" * 64
    base_entry = {"model_id": "qwen3-1.7b-base-q4km", "role": "llm", "tier": 2, "quantization": "Q4_K_M", "size_bytes": 1100000000, "sha256": sha_base, "min_ram_mb": 6144, "default_ctx": 4096, "prompt_template_version": "1.0", "download_url": "https://huggingface.co/example/base.gguf"}
    ft_entry = {**base_entry, "model_id": "localmind-qwen3-1.7b-rag-v1-q4km", "sha256": sha_ft, "download_url": "local://usb-import"}
    upsert_manifest_entry(manifest_path, base_entry, SHARED_DIR)
    final = upsert_manifest_entry(manifest_path, ft_entry, SHARED_DIR)
    ids = [m["model_id"] for m in final["models"]]
    assert ids == ["qwen3-1.7b-base-q4km", "localmind-qwen3-1.7b-rag-v1-q4km"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_export_manifest.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `export/gguf.py` and `export/manifest.py`**

Implement streaming SHA-256, `llama.cpp` command builder (`convert_hf_to_gguf.py` + `llama-quantize`), `merge_and_export_gguf`, and schema-validated `upsert_manifest_entry`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_export_manifest.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ml/src/localmind_ml/export/ ml/tests/test_export_manifest.py
git commit -m "feat(ml): add LoRA merge, GGUF Q4_K_M exporter, and SHA-256 manifest manager"
```

---

### Task 7: Unified `localmind-ml` CLI, Full CPU Test Suite & RTX 4060 Training Runbook

**Files:**
- Create: `ml/src/localmind_ml/cli.py`
- Create: `ml/README.md`
- Test: `ml/tests/test_cli.py`

**Interfaces:**
- Consumes: `fetch_and_assemble_free_dataset`, `run_qlora_training`, `merge_and_export_gguf`, `evaluate_predictions`, `check_promotion_gates`, `log_eval_to_mlflow`, `upsert_manifest_entry`.
- Produces: CLI console script `localmind-ml` (registered in `ml/pyproject.toml` `[project.scripts]`) with subcommands:
  - `localmind-ml build-data --output-dir data/processed --target-size 2000 --seed 42`
  - `localmind-ml train-qlora --config configs/qwen3_1_7b_qlora.yaml [--dry-run]`
  - `localmind-ml export-gguf --base-model Qwen/Qwen3-1.7B --adapter-dir ... --output-dir artifacts/gguf --llama-cpp-dir ...`
  - `localmind-ml eval-gguf --gguf ... --test-jsonl data/processed/test.jsonl --run-name ...`
  - `localmind-ml check-gate --baseline-json ... --candidate-json ...`

- [ ] **Step 1: Write failing CLI tests**

```python
# ml/tests/test_cli.py
import subprocess
import sys

def test_cli_help_lists_all_subcommands():
    proc = subprocess.run([sys.executable, "-m", "localmind_ml.cli", "--help"], capture_output=True, text=True, check=True)
    for cmd in ("build-data", "train-qlora", "export-gguf", "eval-gguf", "check-gate"):
        assert cmd in proc.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv --directory "d:\project AI\ml" run pytest tests/test_cli.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `ml/src/localmind_ml/cli.py` and `ml/README.md`**

Wire `argparse` subcommands cleanly, register `localmind-ml = "localmind_ml.cli:main"` in `ml/pyproject.toml`, and document the exact RTX 4060 step-by-step commands (including PyTorch CUDA install via `uv`, `mlflow ui`, and `llama.cpp` quantize setup) in `ml/README.md`.

- [ ] **Step 4: Run complete `ml/` verification suite**

Run: `uv --directory "d:\project AI\ml" run pytest -v`
Expected: All unit & contract parity tests across Tasks 1–7 PASS with 0 failures.

- [ ] **Step 5: Commit**

```bash
git add ml/pyproject.toml ml/src/localmind_ml/cli.py ml/README.md ml/tests/test_cli.py
git commit -m "feat(ml): add localmind-ml CLI and RTX 4060 end-to-end training runbook"
```

---

## Milestone Verification Gate (End of Plan 1)

After Tasks 1–7 pass all automated CPU tests, execute the real RTX 4060 GPU pipeline to close Plan 1:
1. `localmind-ml build-data` → verify ~2,000 examples across 4 slices, 0 doc leakage, 0 PII, snapshot SHA-256 logged.
2. `localmind-ml eval-gguf` on base `Qwen3-1.7B` `Q4_K_M` → baseline MLflow run recorded.
3. `localmind-ml train-qlora` on RTX 4060 8 GB (~30–60 min) → adapter saved, loss curve logged in MLflow.
4. `localmind-ml export-gguf` → `localmind-qwen3-1.7b-rag-v1-q4km.gguf` generated + SHA-256 added to `model-manifest.json`.
5. `localmind-ml eval-gguf` + `localmind-ml check-gate` → confirm **Promotion Gate = PASS** in MLflow UI (`mlflow ui --backend-store-uri sqlite:///ml/mlflow.db`).

Once Plan 1 is verified, proceed to **Plan 2 (`app/` Native Android + `llama.cpp` JNI + Hybrid RAG + Compose UI + OPPO Find X9 QA)** which will load our freshly trained `localmind-qwen3-1.7b-rag-v1-q4km.gguf` directly onto the OPPO Find X9!
