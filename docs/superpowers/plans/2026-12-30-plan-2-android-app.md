# Plan 2: LocalMind Native Android App (`app/`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` (Native mode — user's chosen quota-saving execution method) to implement this plan task-by-task on a new feature branch `plan-2-android-app`. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the 100% offline, Hardware-Aware 3-Tier native Android application (`LocalMind`) in Kotlin + Jetpack Compose + `llama.cpp` JNI (`arm64-v8a`), powered by our self-trained **`LocalMind-1.7B v2`** GGUF model (plus Tier 1 `Qwen3-0.6B` and Tier 3 `Qwen3-4B` support), with local Markdown notes, PDF/MD/TXT Hybrid RAG with clickable citations, SHA-256 verified downloads/USB sideloading, live `tok/s` & `RAM` telemetry, and real-device QA on **OPPO Find X9 (ColorOS 17, 16 GB RAM, Dimensity 9500)**.

**Architecture:** Clean layered native Android app under `app/` (`core/`, `data/`, `domain/`, `inference/`, `ui/`, `cpp/`) consuming the exact same `shared/*.json` contracts synced from `../shared/` into `assets/shared/`. Heavy native/Android dependencies (`llama.cpp` JNI, ONNX Runtime embedder, Room/SQLite, WorkManager) sit behind clean interfaces (`LlmEngine`, `TextEmbedder`, `DocumentParser`) so every business rule, RAG pipeline, Memory Guard, SHA-256 verifier, and Compose ViewModel state machine is verified via fast JVM TDD unit tests (`./gradlew testDebugUnitTest`), followed by full NDK APK compilation (`./gradlew :app:assembleDebug`) and physical verification on OPPO Find X9 via `adb`.

**Tech Stack:** Kotlin 2.1, Android Gradle Plugin 8.7+, JDK 17, Android SDK 35 (`minSdk 26`, `targetSdk 35`, `arm64-v8a`), Android NDK r27 + CMake 3.22, Jetpack Compose BOM (Material 3, Navigation Compose, `kotlinx-collections-immutable`), Room + bundled FTS5-enabled SQLite (`io.requery:sqlite-android`), `PdfBox-Android`, ONNX Runtime Android (`multilingual-e5-small` INT8), WorkManager + OkHttp, `llama.cpp` pinned tag `b13801`, JUnit 4 + Coroutines Test.

**Spec:** [2026-12-29-localmind-offline-android-ai-design.md](file:///d:/project%20AI/docs/superpowers/specs/2026-12-29-localmind-offline-android-ai-design.md)

## Global Constraints

- **Package & Min/Target SDK:** `com.localmind.app`, `minSdk = 26` (Android 8.0+), `targetSdk = 35`, `abiFilters("arm64-v8a")`. 32-bit `armeabi-v7a` devices show a graceful unsupported explanation screen.
- **APK Size Budget:** Lightweight installable APK (`~30–60 MB`); zero GGUF or ONNX weights bundled inside the APK.
- **100% Offline Runtime & Standard Sandbox Storage:** Works fully in Airplane Mode; standard Android private app-sandbox storage (no SQLCipher in v1).
- **Hardware-Aware 3-Tier Policy + Dev Tier Simulator:**
  - Tier 1 (`totalRam < 6 GB`): `Qwen3-0.6B` (`Q4_K_M`), `n_ctx = 2048`, FTS5-only RAG, `min(4, bigCores)`.
  - Tier 2 (`6 GB .. < 12 GB`): **`LocalMind-1.7B v2`** (`Q4_K_M`, SHA-256 `200ca97d60c02518c7dd4887e542e3c27268a981d09ac49e23739e986e89fb46`, rollback `qwen3-1.7b-base-q4km`), `n_ctx = 4096`, Hybrid FTS5 + lazy-loaded ONNX embedder (released immediately after query embedding; LLM unloaded during heavy batch PDF indexing if `availMem < 1.5 GB`), `min(6, bigCores)`.
  - Tier 3 (`>= 12 GB`, e.g. OPPO Find X9): `Qwen3-4B` (`Q4_K_M`, plus selectable `LocalMind-1.7B v2`), `n_ctx = 4096` (up to `8192`), Hybrid FTS5 + persistent ONNX embedder, CPU ARM64 required v1 baseline (experimental Vulkan deferred post-v1 baseline).
- **Memory Guard Formula:** Pre-load gate requires `availMem >= (fileSizeBytes * 1.35) + 250 MB`; steps down `n_ctx` (`4096 -> 2048 -> 1024`) or recommends switching to a lighter tier instead of risking LMK/OOM crash.
- **Shared Contract Parity:** Must load and match `shared/chunking-config.json` (`chunk_size_chars = 1000`, `chunk_overlap_chars = 160`), `shared/prompt-templates.json` (`[Nguồn #i]` / `[Source #i]`, `/think` / `/no_think`), and pass every case in `shared/golden-fixtures.json`.
- **UI/UX Rules (`ui-ux-pro-max` AI-Native UI):** Material 3 Light (`#FAF5FF` / `#FFFFFF`) & Dark (`#0F111A` / `#181B2A`), Primary `#7C3AED`, Accent `#0891B2`, Stop `#DC2626`, `>= 4.5:1` contrast, bundled Inter font, vector icons only (**zero emojis as structural UI icons**), `>= 48dp` touch targets, edge-to-edge safe areas, `LazyColumn(key = { it.id })`, `ImmutableList`, streaming batched every `33–50 ms`, `values-vi` default + `values` English.

## Review Focus

1. **Cross-platform parity drift (`ml/` Python vs `app/` Kotlin):** `VietnameseNormalizer` (`đ`/`Đ` + NFC/NFD), `DocumentChunker` (NFC-before-sizing, `1000`/`160` overlap), and `PromptBuilder` must pass every fixture in `shared/golden-fixtures.json` identically (pinned in Task 3).
2. **OOM / LMK crash on 4–8 GB devices:** `MemoryGuard` must block unsafe native loads, step down `n_ctx`, and trigger `onTrimMemory()` release of ONNX embedder before LLM (pinned in Task 2).
3. **Corrupted or tampered `.gguf` passing to `llama.cpp`:** `Sha256Verifier` must stream-hash without heap OOM, quarantine/delete `.part` on hash mismatch, and refuse activation (pinned in Task 2 & Task 6).
4. **Stop Generation race condition / stuck UI / native leak:** Atomic `cancel_requested` in C++ + `ChatViewModel` cancellation must preserve partial text, reset to idle cleanly, and accept the next prompt immediately (pinned in Task 5 & Task 7).
5. **Image-only scanned PDFs & FTS5 special-character crashes:** `PdfDocumentParser` must return `NoExtractableText` cleanly instead of indexing empty garbage; `FtsQuerySanitizer` must escape operators (`"`, `*`, `-`, `+`, `()`, `:`, `AND`/`OR`/`NOT`) so arbitrary user queries never throw `SQLiteException` (pinned in Task 4).

## File Structure

- `app/settings.gradle.kts`, `app/build.gradle.kts`, `app/gradle/libs.versions.toml`, `app/app/build.gradle.kts` — Gradle Kotlin DSL project + shared asset sync task + NDK CMake config.
- `app/app/src/main/cpp/{CMakeLists.txt,localmind_jni.cpp}` — `llama.cpp` (`b13801`) ARM64 native build + JNI bridge with atomic cancellation & telemetry.
- `app/app/src/main/kotlin/com/localmind/app/core/{HardwareProfiler.kt,MemoryGuard.kt,Sha256Verifier.kt,ProcessMemoryReader.kt}` — 3-tier detection, Dev Tier Simulator, OOM gate, streaming SHA-256, `VmRSS` reader.
- `app/app/src/main/kotlin/com/localmind/app/domain/{VietnameseNormalizer.kt,DocumentChunker.kt,PromptBuilder.kt,ThinkingCitationParser.kt,FtsQuerySanitizer.kt,HybridRagRetriever.kt}` — pure Kotlin domain logic matching `shared/` contracts.
- `app/app/src/main/kotlin/com/localmind/app/data/{db/,parser/,download/,ModelCatalogRepository.kt}` — Room + bundled FTS5 SQLite, PDF/MD/TXT parsers, WorkManager HTTP Range downloader + SHA-256 verifier + USB SAF importer.
- `app/app/src/main/kotlin/com/localmind/app/inference/{LlmEngine.kt,LlamaCppEngine.kt,FakeLlmEngine.kt,TextEmbedder.kt,OnnxMultilingualE5Embedder.kt}` — inference abstractions & native implementations.
- `app/app/src/main/kotlin/com/localmind/app/ui/{theme/,chat/,knowledge/,models/,LocalMindApp.kt}` — Material 3 AI-Native Compose UI across 3 destinations + ViewModels.
- `app/app/src/main/res/{values-vi/strings.xml,values/strings.xml,font/}` — Vietnamese default & English strings + Inter font.
- `app/app/src/test/kotlin/com/localmind/app/...` — comprehensive JVM TDD unit tests.

---

### Task 0: Local Android Build Toolchain Setup (JDK 17 + Android SDK/NDK r27 + CMake + `adb`)

**Files:**
- Local machine tooling in `D:\AndroidSdk` + `app/local.properties` (gitignored).

- [ ] **Step 1: Install JDK 17 (Temurin) via `winget` and verify `java -version`**
  Run: `winget install --id EclipseAdoptium.Temurin.17.JDK -e --accept-package-agreements --accept-source-agreements`
  Expected: `java -version` prints OpenJDK `17.x`.

- [ ] **Step 2: Install Android Commandline Tools into `D:\AndroidSdk` and download SDK 35, Build-Tools 35, Platform-Tools (`adb`), NDK r27, CMake 3.22**
  Download official Google `commandlinetools-win` zip → extract to `D:\AndroidSdk\cmdline-tools\latest` → accept licenses → install `platform-tools`, `platforms;android-35`, `build-tools;35.0.0`, `ndk;27.2.12479018`, `cmake;3.22.1`.
  Expected: `D:\AndroidSdk\platform-tools\adb.exe version` exits 0 and NDK + CMake directories exist.

---

### Task 1: Android Gradle Scaffold, Shared Assets Sync & Material 3 AI-Native Theme

**Files:**
- Modify: `.gitignore` (add Android/Gradle build ignores + `app/local.properties` + `app/app/src/main/cpp/llama.cpp/`)
- Create: `app/settings.gradle.kts`, `app/build.gradle.kts`, `app/gradle.properties`, `app/gradle/libs.versions.toml`, `app/gradlew`, `app/gradlew.bat`, `app/gradle/wrapper/*`
- Create: `app/app/build.gradle.kts`, `app/app/src/main/AndroidManifest.xml`
- Create: `app/app/src/main/res/values-vi/strings.xml`, `app/app/src/main/res/values/strings.xml`
- Create: `app/app/src/main/kotlin/com/localmind/app/ui/theme/{Color.kt,Type.kt,Theme.kt}`
- Test: `app/app/src/test/kotlin/com/localmind/app/ScaffoldSmokeTest.kt`

- [ ] **Step 1:** Scaffold Gradle Kotlin DSL project with a `syncSharedContracts` pre-build task copying `../shared/*.json` into `app/src/main/assets/shared/`, configure `minSdk = 26`, `targetSdk = 35`, `abiFilters("arm64-v8a")`, and add Material 3 AI-Native theme tokens (`#7C3AED`, `#0891B2`, `#DC2626`, Light & Dark `colorScheme`).
- [ ] **Step 2:** Write `ScaffoldSmokeTest.kt` verifying `shared/chunking-config.json` & `shared/prompt-templates.json` are synced and readable from test assets.
- [ ] **Step 3:** Run `.\gradlew.bat testDebugUnitTest` → Expected: PASS.
- [ ] **Step 4:** Commit (`feat(app): scaffold native Android Gradle project, shared sync, and Material 3 theme`).

---

### Task 2: Hardware Profiler (3-Tier + Dev Simulator), Memory Guard & Streaming SHA-256 Verifier

**Files:**
- Create: `app/app/src/main/kotlin/com/localmind/app/core/HardwareProfiler.kt`
- Create: `app/app/src/main/kotlin/com/localmind/app/core/MemoryGuard.kt`
- Create: `app/app/src/main/kotlin/com/localmind/app/core/Sha256Verifier.kt`
- Create: `app/app/src/main/kotlin/com/localmind/app/core/ProcessMemoryReader.kt`
- Test: `app/app/src/test/kotlin/com/localmind/app/core/CoreHardwareAndSafetyTest.kt`

**Interfaces:**
- Produces: `DeviceTier` (`ENTRY_4GB`, `MAINSTREAM_8GB`, `FLAGSHIP_12GB_PLUS`), `HardwareProfile`, `HardwareProfiler.classify(totalRamBytes, supportedAbis, bigCores, simulatedTierOverride)`, `MemoryDecision` (`Allowed(nCtx)`, `SuggestLighterTier(reason)`), `MemoryGuard.evaluateLoad(fileSizeBytes, availRamBytes, requestedCtx)`, `Sha256Verifier.computeFileSha256(file)` & `verifyOrQuarantine(partFile, expectedSha256)`.

- [ ] **Step 1:** Write failing TDD unit tests covering: 4 GB / 8 GB / 16 GB tier classification, 32-bit `armeabi-v7a` rejection, Developer Tier Simulator override, `MemoryGuard` `n_ctx` step-down (`4096 -> 2048 -> 1024`) & unsafe-load block (Review Focus #2), and streaming SHA-256 match + `.part` deletion on corruption (Review Focus #3).
- [ ] **Step 2:** Run `.\gradlew.bat testDebugUnitTest` → watch RED.
- [ ] **Step 3:** Implement `HardwareProfiler`, `MemoryGuard`, `Sha256Verifier`, `ProcessMemoryReader`.
- [ ] **Step 4:** Run `.\gradlew.bat testDebugUnitTest` → verify GREEN → Commit.

---

### Task 3: Cross-Platform Parity — `VietnameseNormalizer`, `DocumentChunker`, `PromptBuilder` & Citation Parser

**Files:**
- Create: `app/app/src/main/kotlin/com/localmind/app/domain/VietnameseNormalizer.kt`
- Create: `app/app/src/main/kotlin/com/localmind/app/domain/DocumentChunker.kt`
- Create: `app/app/src/main/kotlin/com/localmind/app/domain/PromptBuilder.kt`
- Create: `app/app/src/main/kotlin/com/localmind/app/domain/ThinkingCitationParser.kt`
- Test: `app/app/src/test/kotlin/com/localmind/app/domain/SharedContractParityTest.kt`

**Interfaces:**
- Consumes: `shared/chunking-config.json`, `shared/prompt-templates.json`, `shared/golden-fixtures.json`.
- Produces: `VietnameseNormalizer.normalize(text)`, `DocumentChunker.chunk(text, sourceName, documentId, pageNumber, headingPath)`, `PromptBuilder.buildRagMessages(query, chunks, language, thinking, maxContextChars, historyTurns)`, `ThinkingCitationParser.parse(rawOutput, numChunks)` → `ParsedAssistantResponse(thinkingText, visibleText, validCitationIndices)`.

- [ ] **Step 1:** Write failing TDD tests running EVERY case in `shared/golden-fixtures.json` (Review Focus #1: `đ`/`Đ` + NFC/NFD parity, NFC-before-sizing chunking, VI/EN/Auto prompt headers, `/think` & `/no_think`), plus `<think>...</think>` extraction and out-of-bounds `[Nguồn #9]` filtering.
- [ ] **Step 2:** Run `.\gradlew.bat testDebugUnitTest` → watch RED.
- [ ] **Step 3:** Implement all 4 domain classes identically to Python `ml/`.
- [ ] **Step 4:** Run `.\gradlew.bat testDebugUnitTest` → verify GREEN → Commit.

---

### Task 4: Room DB (Bundled FTS5 SQLite), Document Parsers (PDF/MD/TXT) & Hybrid RAG Retriever

**Files:**
- Create: `app/app/src/main/kotlin/com/localmind/app/data/db/{Entities.kt,Daos.kt,LocalMindDatabase.kt}`
- Create: `app/app/src/main/kotlin/com/localmind/app/data/parser/{DocumentParser.kt,PdfDocumentParser.kt,MarkdownDocumentParser.kt,TxtDocumentParser.kt}`
- Create: `app/app/src/main/kotlin/com/localmind/app/domain/{FtsQuerySanitizer.kt,HybridRagRetriever.kt}`
- Create: `app/app/src/main/kotlin/com/localmind/app/inference/{TextEmbedder.kt,OnnxMultilingualE5Embedder.kt}`
- Test: `app/app/src/test/kotlin/com/localmind/app/domain/RagAndParserTest.kt`

- [ ] **Step 1:** Write failing TDD tests for: `FtsQuerySanitizer` escaping `"C++"`, `a-b`, `foo*`, `AND`/`NOT` (Review Focus #5); `MarkdownDocumentParser` heading breadcrumbs; `PdfDocumentParser` empty/scanned PDF returning `ParseResult.NoExtractableText` (Review Focus #5); `HybridRagRetriever` Tier 1 FTS5-only vs Tier 2/3 RRF (`k=60`) fusion + `<=45%` `n_ctx` budget clipping + scope filtering (`All` / `NotesOnly` / `SelectedDocs`).
- [ ] **Step 2:** Run `.\gradlew.bat testDebugUnitTest` → watch RED.
- [ ] **Step 3:** Implement Room entities/DAOs (with `RequerySQLiteOpenHelperFactory` so FTS5 is guaranteed on all Android 8+ devices), parsers (`PdfBox-Android`), `FtsQuerySanitizer`, `HybridRagRetriever`, and lazy-closable `OnnxMultilingualE5Embedder`.
- [ ] **Step 4:** Run `.\gradlew.bat testDebugUnitTest` → verify GREEN → Commit.

---

### Task 5: Native `llama.cpp` (`b13801`) JNI Bridge (`arm64-v8a`) & `LlmEngine`

**Files:**
- Create: `app/app/src/main/cpp/CMakeLists.txt`
- Create: `app/app/src/main/cpp/localmind_jni.cpp`
- Create: `app/app/src/main/kotlin/com/localmind/app/inference/{LlmEngine.kt,LlamaCppEngine.kt,FakeLlmEngine.kt}`
- Test: `app/app/src/test/kotlin/com/localmind/app/inference/LlmEngineContractTest.kt`

- [ ] **Step 1:** Clone `llama.cpp` tag `b13801` (`--depth 1`, gitignored or submodule) into `app/app/src/main/cpp/llama.cpp` and write `LlmEngineContractTest.kt` testing `FakeLlmEngine` streaming, atomic cancellation within 1 token, and benchmark metrics contract.
- [ ] **Step 2:** Implement `LlmEngine` interface, `FakeLlmEngine`, `CMakeLists.txt` (ARM64-v8a CPU baseline with `GGML_OPENMP=OFF`, NEON/`dotprod`/`i8mm`), `localmind_jni.cpp` (native `loadModel`, `generateStream` checking `std::atomic<bool> cancel_requested` every token, `cancelGeneration`, `runBenchmark`, `unloadModel`, exact `ttftMs` / `promptEvalTps` / `generationTps`), and `LlamaCppEngine`.
- [ ] **Step 3:** Run `.\gradlew.bat testDebugUnitTest :app:assembleDebug` → verify JVM tests PASS and `liblocalmind_jni.so` (`arm64-v8a`) builds into APK cleanly → Commit.

---

### Task 6: Model Catalog, Resumable SHA-256 WorkManager Downloader & Offline USB `.gguf` Sideload

**Files:**
- Create: `app/app/src/main/assets/model-manifest.json` (includes `localmind-qwen3-1.7b-rag-v2-q4km` with exact SHA-256 `200ca97d60c02518c7dd4887e542e3c27268a981d09ac49e23739e986e89fb46`, `qwen3-1.7b-base-q4km`, Tier 1 `Qwen3-0.6B`, Tier 3 `Qwen3-4B`, and `multilingual-e5-small-int8-onnx`)
- Create: `app/app/src/main/kotlin/com/localmind/app/data/ModelCatalogRepository.kt`
- Create: `app/app/src/main/kotlin/com/localmind/app/data/download/{ModelDownloadWorker.kt,LocalGgufImporter.kt}`
- Test: `app/app/src/test/kotlin/com/localmind/app/data/ModelCatalogAndImportTest.kt`

- [ ] **Step 1:** Write failing TDD tests for manifest loading/tier recommendation, HTTP `Range` resume header calculation, SHA-256 corruption quarantine, and offline SAF `.gguf` import matching known manifest SHA-256 vs custom unverified confirmation.
- [ ] **Step 2:** Run `.\gradlew.bat testDebugUnitTest` → watch RED.
- [ ] **Step 3:** Implement `ModelCatalogRepository`, `ModelDownloadWorker` (WorkManager + foreground progress notification + pause/resume + SHA-256), and `LocalGgufImporter`.
- [ ] **Step 4:** Run `.\gradlew.bat testDebugUnitTest` → verify GREEN → Commit.

---

### Task 7: Jetpack Compose UI — Chat Screen (`Trò chuyện`) & Streaming State Machine

**Files:**
- Create: `app/app/src/main/kotlin/com/localmind/app/ui/chat/{ChatUiState.kt,ChatViewModel.kt,ChatScreen.kt,CitationSheet.kt}`
- Test: `app/app/src/test/kotlin/com/localmind/app/ui/chat/ChatViewModelTest.kt`

- [ ] **Step 1:** Write failing TDD tests for `ChatViewModel` using `FakeLlmEngine`: streaming token batching, immediate Stop cancellation preserving partial text & returning to idle (Review Focus #4), `<think>` accordion parsing, clickable `[Nguồn #i]` sheet state, VI/EN/Auto language switch, RAG Scope toggle, 4-turn sliding window, and quick action prompts (*Tóm tắt*, *Rút ý chính*, *Câu hỏi ôn tập*, *Dịch VI↔EN*).
- [ ] **Step 2:** Run `.\gradlew.bat testDebugUnitTest` → watch RED.
- [ ] **Step 3:** Implement `ChatViewModel` and Compose `ChatScreen` (`LazyColumn(key = { it.id })`, `ImmutableList`, `imePadding()`, `>=48dp` targets, vector icons only, live `Model | tok/s | RAM` telemetry strip, red Stop button).
- [ ] **Step 4:** Run `.\gradlew.bat testDebugUnitTest` → verify GREEN → Commit.

---

### Task 8: Jetpack Compose UI — Knowledge Screen, Model & Benchmark Screen & App Wiring

**Files:**
- Create: `app/app/src/main/kotlin/com/localmind/app/ui/knowledge/{KnowledgeViewModel.kt,KnowledgeScreen.kt,NoteEditorDialog.kt}`
- Create: `app/app/src/main/kotlin/com/localmind/app/ui/models/{ModelsBenchmarkViewModel.kt,ModelsBenchmarkScreen.kt}`
- Create: `app/app/src/main/kotlin/com/localmind/app/ui/LocalMindApp.kt`
- Create: `app/app/src/main/kotlin/com/localmind/app/MainActivity.kt`
- Create: `app/app/src/main/kotlin/com/localmind/app/LocalMindApplication.kt` (`ComponentCallbacks2.onTrimMemory()` + dependency container)
- Test: `app/app/src/test/kotlin/com/localmind/app/ui/ModelsAndKnowledgeViewModelTest.kt`

- [ ] **Step 1:** Write failing TDD tests for `KnowledgeViewModel` (create/edit Markdown note auto-reindexing, scanned-PDF notice handling, offline search) and `ModelsBenchmarkViewModel` (Developer Tier Simulator switching Tier 1/2/3, benchmark runner JSON export, `onTrimMemory` release order).
- [ ] **Step 2:** Run `.\gradlew.bat testDebugUnitTest` → watch RED.
- [ ] **Step 3:** Implement `KnowledgeScreen`, `ModelsBenchmarkScreen`, `LocalMindApp` (3-tab bottom nav + 32-bit unsupported guard), `LocalMindApplication`, and `MainActivity`.
- [ ] **Step 4:** Run `.\gradlew.bat testDebugUnitTest :app:assembleDebug` → verify ALL unit tests PASS and debug APK builds cleanly (`<= 60 MB`) → Commit.

---

### Task 9: Real-Device Deployment & E2E Verification on OPPO Find X9 (`adb`)

- [ ] **Step 1:** Connect OPPO Find X9 via USB debugging (`adb devices`), install `app/app/build/outputs/apk/debug/app-debug.apk` (`adb install -r`), and push our self-trained `ml/artifacts/gguf/localmind-qwen3-1.7b-rag-v2-q4km.gguf` (~1.05 GB) to `/sdcard/Download/localmind-qwen3-1.7b-rag-v2-q4km.gguf`.
- [ ] **Step 2:** Verify end-to-end on OPPO Find X9 in **Airplane Mode**:
  1. Import `.gguf` via USB/SAF → confirm SHA-256 `200ca97d...89fb46` shows `Đã xác thực ✓`.
  2. Create a Vietnamese Markdown note & import a test PDF → verify indexing progress & chunk count.
  3. Ask Vietnamese & English questions → verify smooth streaming, instant Stop button, clickable `[Nguồn #i]` citation preview, and live `tok/s` & `RAM`.
  4. Test Developer Tier Simulator (`Tier 1 4GB`, `Tier 2 8GB`, `Tier 3 16GB`).
  5. Run built-in Standard Benchmark on Dimensity 9500 → export JSON report and log the real OPPO Find X9 `TTFT` / `tok/s` / `Peak RAM` into `ml/mlflow.db`!
