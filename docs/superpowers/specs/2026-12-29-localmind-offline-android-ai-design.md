# LocalMind — On-Device / Offline AI Assistant & Personal Knowledge Base for Android

- **Date:** 2026-12-29
- **Status:** Approved (Training-First Rollout)
- **Target Repo:** `d:\project AI`
- **Working Name:** `LocalMind` (`com.localmind.app`) *(Author's call — user may rename at any time)*

---

## 1. Intent & Why

Build a **100% offline, privacy-first On-Device AI Android application** powered by Small Language Models (SLMs) and local Retrieval-Augmented Generation (RAG), backed by a production-grade local Machine Learning engineering pipeline (`ml/`).

The user wants two things to be true at once:
1. **Truly useful daily offline AI experience (Vietnamese primary, English switchable):** Not just a PDF reader, but an all-in-one pocket AI assistant (general offline chat with toggleable deep reasoning, personal Markdown notes, and grounded multi-document QA across PDF/Markdown/TXT with clickable source citations) that works completely in Airplane Mode.
2. **Accessible across Android hardware tiers, not only flagships:** While the primary test device is a flagship **OPPO Find X9 (ColorOS 17, 16 GB RAM, MediaTek Dimensity 9500)**, the app must automatically adapt to run smoothly and safely without Out-Of-Memory (OOM) crashes across entry-level (4 GB RAM), mainstream (6–8 GB RAM), and flagship (12–16 GB+ RAM) Android devices.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **100% Offline Runtime:** Chat, note editing, PDF/MD/TXT ingestion, indexing, RAG search, and inference run entirely on-device with zero network dependency (network is only used optionally to download models, and even model installation supports 100% offline USB sideloading via `.gguf` import).
- **Hardware-Aware 3-Tier Adaptation:** Automatically detect device RAM/CPU/ABI and recommend the optimal GGUF model, context length (`n_ctx`), and RAG mode across 4 GB / 6–8 GB / 12–16 GB+ devices, plus a Developer Tier Simulator so all 3 tiers can be tested on the OPPO Find X9.
- **Bilingual Vietnamese (Primary) & English Experience:** Localized VI/EN UI and independent VI/EN/Auto response-language control, with strong Vietnamese diacritic search and low language-leakage rates.
- **Production-Grade Mobile UX:** Smooth token streaming, instant Stop Generation button, background model download with pause/resume + mandatory SHA-256 verification, and live telemetry (`tok/s`, `TTFT`, `RAM`).
- **End-to-End Reproducible ML Pipeline (`ml/`):** Clear separation between `ml/` (PyTorch, QLoRA 4-bit fine-tuning on local RTX 4060 8 GB, GGUF quantization, automated bilingual RAG evaluation, MLflow tracking & fail-closed promotion gates) and `app/` (native Kotlin + Jetpack Compose + `llama.cpp` JNI).
- **Milestone-Driven TDD & Verification:** Every milestone is verified with automated unit tests (`pytest` for `ml/`, JUnit/Compose tests for `app/`) and real-device checks on OPPO Find X9 before moving forward.

### Non-Goals (Out of Scope for v1)
- iOS / cross-platform Flutter support (deferred; native Android chosen for memory efficiency on 4–6 GB devices and direct `llama.cpp` performance).
- Cloud sync, user accounts, telemetry upload, or remote LLM API fallback.
- Voice input/output (STT/TTS), camera OCR / scanned image-only PDFs, or `.docx` parsing in v1 (clean parser interface left open for v2).
- On-device fine-tuning or training (training happens strictly in `ml/` on PC GPU).

### Anti-Goals (Failure Modes to Actively Prevent)
- **OOM / Android Low Memory Killer (LMK) crashes on 4–6 GB phones** caused by loading LLM + embedding model simultaneously or over-allocating KV cache.
- **Hallucinated citations or fabricated facts in RAG mode** when retrieved documents do not contain the answer.
- **Chinese / wrong-language token leakage** when prompting multilingual Qwen models in Vietnamese.
- **UI jank or unresponsive Stop button** during token streaming on slower CPUs.
- **Train/serve drift** between `ml/` chunking/prompt templates and `app/` Kotlin RAG prompt construction.

---

## 3. Constraints & Environment

- **Primary Test Device:** OPPO Find X9, ColorOS 17, 16 GB RAM, MediaTek Dimensity 9500 (`arm64-v8a`). Currently the only physical test handset available; Tier 1 (4 GB) and Tier 2 (6–8 GB) are **RAM-budget-engineered best-effort targets** validated during development via Android Emulator low-RAM AVD profiles (4 GB / 6 GB / 8 GB) and the in-app Developer Tier Simulator on Find X9, with physical 4–8 GB QA deferred until before public release (plus optional smaller `Q3_K_M`/`IQ4_XS` quant fallback if needed on real 4 GB phones).
- **Target Device Breadth:** 64-bit Android devices (`arm64-v8a`), `minSdk = 26` (Android 8.0+), `targetSdk = 35` *(Author's call: `minSdk 26` covers >97% active 64-bit devices while providing modern `java.time`, `Storage Access Framework`, and Vulkan 1.1 support; 32-bit `armeabi-v7a` devices are gracefully unsupported with an explanatory screen).*
- **Local ML Hardware:** Windows 11 laptop with **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)**, `git`, and `uv` preinstalled.
- **Android Build Prerequisites (Not Yet Installed Locally):** JDK 17, Android SDK, Android NDK (r27+), CMake, and `adb` are not yet present in `PATH` and must be installed in Milestone 0 before compiling `app/`.
- **APK Size Budget:** Keep installable APK lightweight (~30–60 MB) by never bundling GGUF model weights inside the APK; models are downloaded on demand with SHA-256 verification or sideloaded via USB/SAF.

---

## 4. Approaches Considered

| Criterion | Approach A *(Chosen)* | Approach B | Approach C |
| :--- | :--- | :--- | :--- |
| **Mobile Stack** | **Native Android (Kotlin + Jetpack Compose)** | Flutter (Dart) | Native Android (Kotlin + Jetpack Compose) |
| **Inference Runtime** | **`llama.cpp` native (C++/JNI, GGUF `Q4_K_M`, ARM64 + optional Vulkan)** | `llama.cpp` via `dart:ffi` | Google LiteRT / MediaPipe LLM Inference |
| **Model Family** | **Qwen3 family (`0.6B` / `1.7B` / `4B` GGUF)** | Qwen3 family (GGUF) | Gemma 3 (`1B` / `4B` `.litertlm`) |
| **Why Chosen / Rejected** | **Selected:** Zero bridge overhead, saves ~80–150 MB baseline RAM vs Flutter (crucial for 4–6 GB devices), direct JNI cancellation & native RAM/tok/s telemetry, seamless custom QLoRA → GGUF export. | Rejected for v1: Higher baseline RAM overhead and extra FFI/build complexity; user confirmed Android-first. | Rejected for v1: Exporting custom LoRA fine-tuned weights to LiteRT is more rigid than GGUF, and Qwen3 offers stronger Vietnamese quality + native Thinking Mode toggle. |

**ML Rollout Approach (Confirmed by User — Training-First):**
- **Phase 1 (Training-First — `ml/` & `shared/`):** Build the free ~2,000-example bilingual VI/EN Grounded RAG dataset, run 4-bit QLoRA fine-tuning on RTX 4060 8 GB for **`Qwen/Qwen3-1.7B`** (creating **`LocalMind-1.7B`**), quantize to `GGUF Q4_K_M`, and prove quality gains over base `Qwen3-1.7B` in MLflow via fail-closed promotion gates (~1–2 hours total local GPU runtime).
- **Phase 2 (Android App — `app/`):** Build the native Android (Kotlin + Jetpack Compose + `llama.cpp` JNI) app with 3-tier hardware adaptation and deploy the user's own fine-tuned **`LocalMind-1.7B`** (plus Tier 1 `Qwen3-0.6B` and Tier 3 `Qwen3-4B` options, with base `Qwen3-1.7B` kept as benchmark baseline/rollback) onto the OPPO Find X9.

---

## 5. System Architecture

### 5.1 Monorepo Structure

```text
d:\project AI\
├── docs/superpowers/
│   ├── specs/                   # Design documents
│   └── plans/                   # Milestone implementation plans
├── shared/                      # Single Source of Truth contracts between ml/ and app/
│   ├── model-manifest.schema.json
│   ├── prompt-templates.json    # Grounded RAG & chat system prompts (VI/EN)
│   └── chunking-config.json     # Shared chunk size, overlap, and golden parity fixtures
├── ml/                          # Python ML pipeline (uv-managed, RTX 4060 8GB)
│   ├── pyproject.toml
│   ├── configs/                 # Typed YAML/JSON configs for quantize, train, eval
│   ├── src/localmind_ml/
│   │   ├── data/                # Dataset contracts, leakage checks, VI/EN RAG builders
│   │   ├── training/            # QLoRA SFT (PyTorch + PEFT + bitsandbytes + TRL)
│   │   ├── export/              # Adapter merge, HF->GGUF convert, Q4_K_M quantize, SHA-256 manifest
│   │   ├── eval/                # Bilingual RAG eval harness + MLflow logger + promotion gates
│   │   └── cli.py
│   └── tests/                   # pytest unit & contract parity tests (CPU-runnable)
└── app/                         # Native Android app (Kotlin + Jetpack Compose + NDK)
    ├── app/src/main/
    │   ├── cpp/                 # CMake + llama.cpp submodule/pin + JNI bridge
    │   ├── kotlin/com/localmind/app/
    │   │   ├── core/            # HardwareProfiler, MemoryGuard, Sha256Verifier, Telemetry
    │   │   ├── data/            # Room DB (Notes, Docs, Chunks, FTS5, Chats), WorkManager downloads
    │   │   ├── domain/          # Chunker, VietnameseNormalizer, HybridRagRetriever, PromptBuilder
    │   │   ├── inference/       # LlmEngine interface, LlamaCppEngine, OnnxEmbedder, FakeLlmEngine
    │   │   └── ui/              # Theme (Material 3), Chat, Knowledge, Models/Benchmark screens
    │   └── res/                 # values-vi (default), values (en), vector drawables
    └── app/src/test/            # JUnit unit & golden parity tests
```

### 5.2 Hardware-Aware 3-Tier Adaptive Policy

On launch, `HardwareProfiler` inspects `ActivityManager.MemoryInfo.totalMem`, `availMem`, `Build.SUPPORTED_ABIS`, CPU big-core count, `/proc/cpuinfo` (`asimddp`, `i8mm`), and Vulkan 1.1+ availability, assigning a default tier (overridable by the user in Settings and via a **Developer Tier Simulator** for testing all 3 tiers on OPPO Find X9):

| Tier | Detection Rule | Default Model (`GGUF Q4_K_M`) | Peak RSS Budget | Default `n_ctx` | RAG Engine | Backend & Threads |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1 — Entry** | Total RAM `< 6 GB` (e.g., 4 GB) | `Qwen3-0.6B` (~450 MB) | `<= 1.1 GB` | `2048` | **FTS5-only** (BM25 + VI diacritic normalization; ~0 MB extra RAM) | CPU ARM64 (`n_gpu_layers=0`), `min(4, bigCores)` |
| **Tier 2 — Mainstream** | Total RAM `6 GB .. < 12 GB` (e.g., 6–8 GB) | `Qwen3-1.7B` (~1.1 GB; upgraded to QLoRA fine-tuned v1 in Phase 2) | `<= 2.2 GB` | `4096` | **Hybrid FTS5 + ONNX Embedding** (`multilingual-e5-small` INT8 ~120 MB; loaded only during short query embedding / indexing and immediately released afterward) | CPU ARM64 (`n_gpu_layers=0`), `min(6, bigCores)` |
| **Tier 3 — Flagship** | Total RAM `>= 12 GB` (e.g., OPPO Find X9 16 GB) | `Qwen3-4B` (~2.6 GB) | `<= 4.5 GB` | `4096` (adjustable up to `8192`) | **Hybrid FTS5 + Persistent ONNX Embedding** (kept resident for instant query embedding) | CPU ARM64 required v1 baseline + **opt-in experimental Vulkan GPU toggle** *(Author's call: `GGML_VULKAN=ON` added as a post-baseline milestone so Milestone 0 avoids shader-compiler risks)* |

### 5.3 Memory Guard & Native Runtime Lifecycle

- **Pre-Load Memory Gate:** Before loading a GGUF file, `MemoryGuard` verifies `availMem >= (fileSizeBytes * 1.35) + 250 MB` *(Author's call: calibrated so `Qwen3-0.6B` ~450 MB remains loadable on real 4 GB phones while keeping OOM headroom)*. If headroom is tight, it steps down `n_ctx` (`4096 -> 2048 -> 1024`) or alerts the user with a one-tap option to switch to a lighter tier (or optional `Q3_K_M`/`IQ4_XS` quant if needed on physical 4 GB devices) instead of risking an LMK kill.
- **Tier 2 Query vs Batch Indexing Memory Policy:** On Tier 2 (6–8 GB), **single chat-turn query embedding** loads the `multilingual-e5-small` INT8 ONNX session briefly alongside the LLM, computes the 384-dim query vector, and **immediately closes the ONNX session** (avoiding slow LLM unload/reload on every turn). During **heavy PDF batch indexing**, if `availMem < 1.5 GB`, the LLM is cleanly unloaded before batch embedding and reloaded on the next chat turn.
- **`ComponentCallbacks2.onTrimMemory()` Handling:**
  - `TRIM_MEMORY_RUNNING_LOW` / `BACKGROUND`: release ONNX embedder session first.
  - `TRIM_MEMORY_RUNNING_CRITICAL`: cancel active generation if backgrounded, free KV cache / unload LLM gracefully, and transparently reload on foreground resume.
- **Deterministic Low-Latency Cancellation:** The JNI bridge exposes an atomic `std::atomic<bool> cancel_requested` flag checked on every decoded token inside `llama.cpp`'s decode loop. Pressing **Stop (`■`)** halts generation within 1 token (~30–100 ms), preserves partial output cleanly, and keeps the session reusable without memory leaks.
- **Telemetry Capture:** C++ bridge returns exact `ttft_ms` (time to first token), `prompt_eval_tps`, `generation_tps`, and generated token count; Kotlin reads process `VmRSS` from `/proc/self/status` plus `ActivityManager.MemoryInfo` for live RAM display.

### 5.4 Model & Asset Hosting / Delivery *(Author's call)*
- **Manifest Delivery:** Bundled static `model-manifest.json` inside the APK (zero custom backend server required for v1), with optional manual manifest refresh later.
- **Base Models & Embedder:** Downloaded on demand from public Hugging Face Hub CDN URLs (supporting HTTP `Range` for pause/resume + mandatory SHA-256 verification):
  - `Qwen3-0.6B`, `Qwen3-1.7B`, and `Qwen3-4B` `Q4_K_M` GGUFs.
  - `multilingual-e5-small` INT8 ONNX model + tokenizer files (~120 MB, downloaded once when enabling Hybrid RAG on Tier 2/3, never bundled inside the APK).
- **Phase 2 Custom Fine-Tuned Model:** Distributed via USB/SAF local `.gguf` import first, and optionally hosted on a user-owned Hugging Face repo / GitHub Release referenced in a versioned manifest entry.

---

## 6. Local Storage, Document Ingestion & Hybrid RAG

### 6.1 Supported Inputs (v1)
- **In-App Markdown Notes:** Full create/edit/delete editor stored in Room SQLite; edits trigger incremental re-chunking & re-indexing.
- **Imported Documents via Android SAF (`ACTION_OPEN_DOCUMENT`):**
  - `.pdf` — extracted offline using **`PdfBox-Android`** *(Author's call: pure JVM/Android library, strong Unicode/Vietnamese text extraction, no proprietary native bloat)*, retaining page numbers.
  - `.md` — parsed preserving heading breadcrumbs (`# H1 > ## H2`).
  - `.txt` — UTF-8 text ingestion.
  - If a PDF yields near-empty text (e.g., scanned image-only PDF), show a clear non-crashing notice explaining that OCR is not included in v1.
- **Storage Security (Confirmed by User):** Standard **Android private app-sandbox storage** is used in v1 (no SQLCipher / Android Keystore database encryption at rest in v1). The repository/database layer is kept cleanly separated so encryption at rest can be added in v2 if desired.

### 6.2 Shared Chunking & Vietnamese Normalization Contract
Defined in `shared/chunking-config.json` and unit-tested for parity in both `ml/` and `app/`:
- Recursive splitting by headings → paragraphs → sentences → characters targeting **~1,000 characters (~250–300 tokens)** per chunk with **~160 characters (~40–50 tokens)** overlap *(Author's call: sized so 4 retrieved chunks ≈ 1,000–1,200 tokens, fitting cleanly inside both Tier 1 `n_ctx=2048` and QLoRA `max_seq_length=2048` without truncating citations)*.
- Each chunk stores: `chunk_id`, `document_id`, `source_name`, `page_number` (nullable), `heading_path` (nullable), `chunk_index`, `content_raw`, `content_normalized` (lowercase + Unicode NFD diacritic-stripped + `đ/Đ -> d`), and optional `embedding_blob` (`float16` or quantized `int8` vector, 384-dim for `multilingual-e5-small`).
- Dual-column SQLite FTS5 indexing on `content_raw` (boosted exact diacritic match) and `content_normalized` (accent-insensitive fallback for fast mobile typing), using a **bundled SQLite build with FTS5 guaranteed enabled** *(Author's call: stock Android SQLite on older OEM API 26+ ROMs does not reliably compile FTS5)*.

### 6.3 Retrieval, Multi-Turn Chat & Grounded Prompting
- **`RAG + Scope` Options *(Author's call)*:** `Tất cả` (All notes + documents), `Chỉ ghi chú` (Notes only), or `Tài liệu đang chọn` (user-selected subset of documents).
- **Tier 1 (FTS5-only):** Top-4 chunks by BM25 score.
- **Tier 2 & 3 (Hybrid):** Top-15 FTS5 BM25 candidates + Top-15 cosine-similarity candidates over SQLite-stored chunk embeddings → **Reciprocal Rank Fusion (`RRF`, `k = 60`)** → Top-4 chunks (clipped to fit `<= 45%` of active `n_ctx` token budget).
- **Multi-Turn & KV-Cache Policy *(Author's call)*:** Keep a sliding window of the last 4 chat turns (clipped to token budget), run RAG retrieval using the latest user message (no extra LLM query-rewrite pass in v1), and reuse prefix KV cache within the same session/scope (reset KV cache cleanly when switching models or RAG scope).
- **Grounded Prompt Contract (`shared/prompt-templates.json`):**
  - Injects numbered blocks `[Nguồn #1 | file | trang X] ...` (or `[Source #1 | ...]`).
  - Instructs model to answer in the user's selected language (`VI` / `EN` / `Auto`), cite `[Nguồn #i]` inline for factual claims, and explicitly state when the provided documents do not contain enough information (abstention).
  - Supports Qwen3 Thinking Mode toggle by switching between `/think` and `/no_think` prompt control and parsing `<think>...</think>` spans into a collapsible UI block.

---

## 7. Mobile UI/UX Design System

Grounded in the `ui-ux-pro-max` **AI-Native UI** system and Jetpack Compose best practices:

- **Visual Direction:** Clean, minimal-chrome Material 3 interface supporting both **Light Mode** and **Dark Mode** (via semantic `MaterialTheme.colorScheme` tokens — no hardcoded screen colors; `>= 4.5:1` text contrast in both modes).
  - **Primary:** `#7C3AED` (AI Purple) | **Secondary:** `#A78BFA` | **Accent/CTA:** `#0891B2` (Cyan) | **Destructive/Stop:** `#DC2626` | **Light Background:** `#FAF5FF` / Card `#FFFFFF` | **Dark Background:** `#0F111A` / Surface `#181B2A`.
  - **Typography:** Bundled **Inter** variable font (full Vietnamese diacritic coverage) + monospace font for code blocks & benchmark telemetry.
  - **Icons:** Vector drawables only (Material Symbols / Lucide-style consistent 24dp stroke icons; **zero emojis as structural UI icons**).
- **3 Primary Destinations (Bottom Navigation Bar, edge-to-edge safe areas, `>= 48dp` touch targets):**
  1. **Chat (`Trò chuyện`):**
     - Compact telemetry strip (`Model | 18.4 tok/s | 3.1 GB RAM`) + quick toggle chips (`VI/EN`, `Thinking`, `RAG + Scope`).
     - Streaming `LazyColumn` with stable `key = { it.id }` and `ImmutableList` state; token updates throttled/batched at ~33–50 ms so UI stays locked at 60/120 fps even on entry-level phones.
     - Collapsible `<think>` reasoning accordion, clickable `[Nguồn #i]` citation chips opening a source preview bottom sheet, one-tap document action chips (*Tóm tắt*, *Rút ý chính*, *Câu hỏi ôn tập*, *Dịch VI↔EN*), and immediate red **Stop (`■`)** button replacing Send while generating.
  2. **Knowledge (`Kho tri thức`):**
     - Floating/top actions for `+ Ghi chú mới` and `+ Nhập tài liệu (PDF/MD/TXT)`.
     - Instant offline search bar across notes & documents, document cards showing file type icon, page/chunk count, and live cancellable indexing progress bar.
  3. **Models & Benchmark (`Model & Hiệu năng`):**
     - Device Hardware Card (RAM, SoC/ABI, Recommended Tier, Developer Tier Simulator).
     - Tiered Model Catalog with download progress (`%`, `MB/s`), Pause/Resume, **SHA-256 verification badge**, Delete/Activate actions, and **Import `.gguf` from device storage** (USB sideload).
     - Performance Controls (CPU thread slider, `n_ctx` selector, Vulkan GPU toggle on Tier 3) + **Run Standard Benchmark** button showing `TTFT`, `Prompt tok/s`, `Decode tok/s`, `Peak RAM` and JSON export.

---

## 8. ML Engineering Pipeline (`ml/`)

Following `mle-workflow`, `peft-fine-tuning`, and `mlflow`:

### 8.1 Data Contract & Leakage Controls
- **Data Sourcing Policy (Confirmed by User):** **100% free local/open data pipeline** — zero paid external LLM APIs. The Phase 2 SFT corpus is built strictly from open public datasets, deterministic formatting/filtering scripts, and optional local synthetic generation on the user's RTX 4060 8 GB laptop.
- **Bilingual Grounded RAG Dataset (Phase 2):** 1,500–3,000 curated supervised fine-tuning (SFT) examples formatted with `shared/prompt-templates.json`, covering 4 balanced slices:
  1. Vietnamese document QA with inline `[Nguồn #i]` citations (~45%)
  2. English document QA with inline `[Source #i]` citations (~20%)
  3. Cross-lingual QA (VI query over EN context & EN query over VI context) (~15%)
  4. Unanswerable / Abstention examples (context does not support the answer → polite refusal, zero hallucination) (~20%)
- **Split & Integrity Rules:** Group split strictly by `source_doc_id` (80% train / 10% val / 10% held-out test) to guarantee zero document leakage; PII scrub check; deterministic SHA-256 dataset snapshot logged in MLflow.

### 8.2 QLoRA Fine-Tuning Recipe (Calibrated for RTX 4060 Laptop 8 GB VRAM)
- **Primary Model:** `Qwen/Qwen3-1.7B` (mainstream hero model so 6–8 GB phones gain major Vietnamese RAG quality). Optional follow-up run on `Qwen/Qwen3-4B` once `1.7B` passes all gates.
- **Configuration:** 4-bit NF4 double quantization (`bitsandbytes`, `bnb_4bit_compute_dtype=bfloat16`), `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear")`, `gradient_checkpointing=True`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `max_seq_length=2048` (paired with ~1,000-char chunks in Section 6.2 so 4 chunks + prompt + answer fit without truncation), cosine LR schedule (`2e-4`), seed `42`, assistant-only loss masking via TRL `SFTTrainer`.
- **Thinking Mode Preservation *(Author's call)*:** Phase 2 grounded RAG SFT focuses on `/no_think` direct cited answers for fast mobile latency, mixed with a small replay subset (~10–15%) of general `/think` examples so the toggleable reasoning mode does not regress.
- **Export Pipeline:** Merge LoRA adapter into BF16 base weights (with CPU offload if VRAM constrained) → convert via `llama.cpp`'s `convert_hf_to_gguf.py` → quantize to `Q4_K_M` via `llama-quantize` → compute SHA-256 & update `model-manifest.json`.

### 8.3 Evaluation Harness, MLflow Tracking & Fail-Closed Promotion Gates
- **Tracking:** Local MLflow tracking (`ml/mlflow.db` SQLite store + `ml/mlartifacts/`) logging git SHA, config hash, dataset snapshot SHA-256, hyperparameters, per-slice metrics, and quantized GGUF metadata (including optional imported OPPO Find X9 on-device benchmark JSON).
- **Automated Metrics across 4 Eval Slices (VI, EN, Cross-lingual, Abstention) *(Author's call: deterministic & offline-reproducible in CI)*:**
  - `citation_format_valid` (valid `[Nguồn #i]` / `[Source #i]` index within retrieved context)
  - `answer_faithfulness_f1` (deterministic normalized token/key-fact overlap against reference answer & retrieved context; human spot-check recommended before promotion)
  - `abstention_accuracy` (correctly refuses unanswerable queries without fabricating facts)
  - `language_compliance` (responds in requested language with `< 1%` unexpected CJK/wrong-language leakage)
  - `artifact_size_mb`, PC `llama-bench` `eval_decode_tps` (regression smoke check), and separate on-device OPPO Find X9 benchmark log (`TTFT`, `tok/s`, `peak_ram_mb`, warm-up + `±15%` thermal tolerance).
- **Promotion Gate (Fail-Closed for Fine-Tuned `Qwen3-1.7B` vs Base `Qwen3-1.7B`):**
  - `citation_format_valid >= 0.90` (or `>= +15pp` over base)
  - `abstention_accuracy >= 0.85` and `>= base`
  - `language_compliance >= 0.95`
  - No slice regression on `answer_faithfulness_f1` exceeding `-0.01`
  - `artifact_size_mb` and PC `eval_decode_tps` within `±5%` of base `Q4_K_M`.
- **Rollback Strategy:** Manifest entries are immutable & versioned (`qwen3-1.7b-base-q4km`, `localmind-qwen3-1.7b-rag-v1-q4km`); the app can revert to the base model immediately without affecting user notes or indexed documents.

---

## 9. Testing, TDD & Milestone Verification Plan (High-Level)

Every milestone will follow TDD (failing unit tests first → minimal implementation → full verification pass):
- **`ml/` Automated Tests (`pytest`):** Data contract schema & zero-leakage split tests, chunker parity against `shared/chunking-config.json`, prompt template rendering tests, SHA-256 manifest schema validation, eval metric & fail-closed promotion gate tests (all runnable on CPU).
- **`app/` Automated Tests (`./gradlew testDebugUnitTest`):** `HardwareProfiler` 3-tier classification, `MemoryGuard` headroom & `n_ctx` fallback logic, `VietnameseNormalizer` + `Chunker` golden parity tests, `HybridRagRetriever` (FTS5 + RRF) tests, `Sha256Verifier` streaming hash & corruption rejection tests, `ChatViewModel` streaming/throttling/Stop-cancellation state machine tests using `FakeLlmEngine`.
- **Real-Device & Low-RAM Verification:**
  - **OPPO Find X9 (physical via `adb`):** Full Airplane Mode test (import PDF + Markdown note → query in VI & EN → verify clickable citations), Tier Simulator verification (Tier 1 / 2 / 3), corrupted GGUF SHA-256 rejection test, USB sideload test, Stop button latency check, and benchmark report capture (`CPU` vs experimental `Vulkan`).
  - **Low-RAM Simulation (during dev, since only Find X9 is physically available):** Validate Tier 1 (4 GB) and Tier 2 (6–8 GB) memory budgets and `MemoryGuard` fallback paths using Android Emulator low-RAM AVD profiles (4 GB / 6 GB / 8 GB). Physical 4–8 GB handset QA is deferred until before public release.

---

## 10. Decisions Explicitly Left to the Builder (Planning & Implementation)

- Exact dependency versions (Gradle/AGP, Compose BOM, Room, WorkManager, ONNX Runtime Android, `llama.cpp` pinned commit SHA, Python package pins in `uv.lock`).
- Exact SQLite schema column types, Room DAOs, migrations, and vector serialization layout (`ByteArray` float16 vs int8).
- Exact public Hugging Face source datasets selected to assemble the Phase 2 bilingual VI/EN RAG SFT corpus (subject to the Section 8.1 data contract & license check).
- Exact milestone breakdown and task ordering (to be authored in `writing-plans` once this design doc is approved).
