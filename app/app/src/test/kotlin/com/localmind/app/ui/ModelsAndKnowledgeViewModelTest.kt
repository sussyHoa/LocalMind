package com.localmind.app.ui

import com.localmind.app.core.DeviceTier
import com.localmind.app.core.HardwareProfiler
import com.localmind.app.data.parser.ParseResult
import com.localmind.app.inference.FakeLlmEngine
import com.localmind.app.ui.knowledge.KnowledgeViewModel
import com.localmind.app.ui.models.ModelsBenchmarkViewModel
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelsAndKnowledgeViewModelTest {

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
}
