package com.localmind.app.ui

import com.localmind.app.core.DeviceTier
import com.localmind.app.core.HardwareProfiler
import com.localmind.app.data.parser.ParseResult
import com.localmind.app.inference.FakeLlmEngine
import com.localmind.app.ui.knowledge.KnowledgeViewModel
import com.localmind.app.ui.models.ModelDownloadState
import com.localmind.app.ui.models.ModelsBenchmarkViewModel
import com.localmind.app.ui.models.formatDownloadProgress
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ModelsAndKnowledgeViewModelTest {

    @get:Rule
    val tempDir = TemporaryFolder()

    @Test
    fun knowledgeViewModelSavesNoteHandlesScannedPdfAndFiltersSearch() = runTest {
        val vm = KnowledgeViewModel()
        val res = vm.saveMarkdownNote("Hợp đồng 2026", "# Bảo hành\nThời hạn bảo hành 24 tháng.")
        assertTrue(res is ParseResult.Success)
        assertEquals(1, vm.uiState.value.items.size)

        vm.updateSearch("hợp đồng")
        assertEquals(1, vm.filteredItems().size)
        vm.updateSearch("không có")
        assertEquals(0, vm.filteredItems().size)

        vm.reportScannedPdfNotice("scan_doc.pdf")
        assertTrue(vm.uiState.value.statusMessage?.contains("OCR") == true)

        vm.reportError("Lỗi đọc file")
        assertEquals("Lỗi đọc file", vm.uiState.value.statusMessage)
    }

    @Test
    fun knowledgeViewModelEditsAndDeletesNotes() = runTest {
        val deleted = mutableListOf<String>()
        val vm = KnowledgeViewModel(onDeletePersisted = { deleted.add(it) })
        vm.saveMarkdownNote("Nháp 1", "Nội dung ban đầu")
        val id = vm.uiState.value.items.first().documentId

        vm.saveMarkdownNote("Bản sửa", "Nội dung mới", existingId = id)
        assertEquals(1, vm.uiState.value.items.size)
        assertEquals("Bản sửa", vm.uiState.value.items.first().title)
        assertEquals("Nội dung mới", vm.uiState.value.items.first().rawContent)

        vm.deleteDocument(id)
        assertEquals(listOf(id), deleted)
        assertTrue(vm.uiState.value.items.isEmpty())
    }

    @Test
    fun modelsViewModelSimulatesTiersExportsBenchmarkAndTrimsMemoryInOrder() {
        val profile = HardwareProfiler.classify(16L * 1024 * 1024 * 1024, listOf("arm64-v8a"), 8)
        val engine = FakeLlmEngine()
        val vm = ModelsBenchmarkViewModel(profile, emptyList(), engine, availRamProvider = { 4L * 1024 * 1024 * 1024 })

        vm.setSimulatedTier(DeviceTier.ENTRY_4GB)
        assertEquals(DeviceTier.ENTRY_4GB, vm.uiState.value.profile.activeTier)
        assertTrue(vm.uiState.value.profile.isSimulated)
        assertEquals(2048, vm.uiState.value.selectedCtx)

        assertTrue(vm.activateLocalModel("localmind-v2", "/models/v2.gguf", 1056L * 1024 * 1024, true))
        val report = vm.runBenchmark()
        assertNotNull(report)
        val json = vm.exportBenchmarkJson()
        assertTrue(json?.contains("generation_tps") == true)

        val events = mutableListOf<String>()
        vm.handleTrimMemory(level = 10, releaseEmbedder = { events.add("embedder") }, unloadLlm = { events.add("llm") })
        assertEquals(listOf("embedder"), events)

        events.clear()
        vm.handleTrimMemory(level = 20, releaseEmbedder = { events.add("embedder") }, unloadLlm = { events.add("llm") })
        assertEquals("UI_HIDDEN (20) must NOT unload LLM", listOf("embedder"), events)

        events.clear()
        vm.handleTrimMemory(level = 15, releaseEmbedder = { events.add("embedder") }, unloadLlm = {
            events.add("llm")
            engine.unloadModel()
        })
        assertEquals(listOf("embedder", "llm"), events)
        assertFalse(engine.isLoaded)
    }

    @Test
    fun modelsViewModelTracksInstalledFilesDownloadStateAndDeletesActiveModel() {
        val profile = HardwareProfiler.classify(16L * 1024 * 1024 * 1024, listOf("arm64-v8a"), 8)
        val engine = FakeLlmEngine()
        val vm = ModelsBenchmarkViewModel(profile, emptyList(), engine, availRamProvider = { 4L * 1024 * 1024 * 1024 })
        val modelsDir = tempDir.newFolder("models")
        val gguf = java.io.File(modelsDir, "localmind-qwen3-0.6b-rag-v1-q4km.gguf").apply { writeBytes(ByteArray(128)) }
        java.io.File(modelsDir, "partial.gguf.part").apply { writeBytes(ByteArray(64)) }

        vm.refreshInstalledFiles(modelsDir)
        assertEquals(mapOf("localmind-qwen3-0.6b-rag-v1-q4km" to 128L), vm.uiState.value.installedFiles)

        vm.updateDownloadState("localmind-qwen3-0.6b-rag-v1-q4km", ModelDownloadState.Downloading(45, 45L, 100L, 12.5))
        val dl = vm.uiState.value.downloads["localmind-qwen3-0.6b-rag-v1-q4km"] as? ModelDownloadState.Downloading
        assertEquals(45, dl?.progressPct)

        vm.updateDownloadState("localmind-qwen3-0.6b-rag-v1-q4km", ModelDownloadState.Idle)
        assertTrue(vm.uiState.value.downloads.isEmpty())

        assertTrue(vm.activateLocalModel("localmind-qwen3-0.6b-rag-v1-q4km", gguf.absolutePath, gguf.length(), true))
        var unloadedCalled = false
        vm.deleteInstalledModel("localmind-qwen3-0.6b-rag-v1-q4km", modelsDir) { unloadedCalled = true }
        assertTrue(unloadedCalled)
        assertFalse(engine.isLoaded)
        assertNull(vm.uiState.value.activeModelId)
        assertFalse(gguf.exists())
        assertTrue(vm.uiState.value.installedFiles.isEmpty())
    }

    @Test
    fun formatDownloadProgressEscapesPercentWithoutThrowing() {
        val zero = formatDownloadProgress(0, 0L, 396710656L, 0.0)
        assertTrue("Expected 0% in: $zero", zero.contains("0%"))
        assertEquals("Đang tải: 0% (0 / 378 MB · 0.0 MB/s)", zero)

        val mid = formatDownloadProgress(42, 160L * 1024 * 1024, 380L * 1024 * 1024, 8.4)
        assertTrue("Expected 42% in: $mid", mid.contains("42%"))
        assertEquals("Đang tải: 42% (160 / 380 MB · 8.4 MB/s)", mid)
    }

    @Test
    fun modelsViewModelTracksLoadedConfigGuardsBenchmarkAndResetsShaOnTrim() {
        val profile = HardwareProfiler.classify(16L * 1024 * 1024 * 1024, listOf("arm64-v8a"), 8)
        val engine = FakeLlmEngine()
        val vm = ModelsBenchmarkViewModel(profile, emptyList(), engine, availRamProvider = { 4L * 1024 * 1024 * 1024 })

        vm.setContextLength(2048)
        vm.setThreads(4)
        assertTrue(vm.activateLocalModel("m1", "/models/m1.gguf", 400L * 1024 * 1024, true))
        assertEquals(2048, vm.uiState.value.loadedCtx)
        assertEquals(4, vm.uiState.value.loadedThreads)
        assertTrue(vm.uiState.value.activeModelShaVerified)

        // Changing UI slider updates selectedCtx/Threads but NOT loadedCtx until reload
        vm.setContextLength(4096)
        assertEquals(2048, vm.uiState.value.loadedCtx)

        // Benchmark refused while chat is generating
        assertNull(vm.runBenchmark(isChatGenerating = true))
        assertTrue(vm.uiState.value.statusMessage?.contains("chờ AI") == true)

        // Trim memory resets activeModelShaVerified too
        vm.handleTrimMemory(level = 15, releaseEmbedder = {}, unloadLlm = { engine.unloadModel() })
        assertNull(vm.uiState.value.activeModelId)
        assertFalse(vm.uiState.value.activeModelShaVerified)

        // Verifying state stored cleanly
        vm.updateDownloadState("m1", ModelDownloadState.Verifying)
        assertEquals(ModelDownloadState.Verifying, vm.uiState.value.downloads["m1"])
    }
}
