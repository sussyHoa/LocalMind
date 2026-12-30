package com.localmind.app.ui.chat

import com.localmind.app.domain.DocumentChunk
import com.localmind.app.domain.PromptBuilder
import com.localmind.app.domain.PromptTemplates
import com.localmind.app.domain.RagScope
import com.localmind.app.inference.FakeLlmEngine
import kotlinx.collections.immutable.persistentListOf
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class ChatViewModelTest {

    private fun buildPromptBuilder(): PromptBuilder {
        val raw = javaClass.classLoader!!.getResourceAsStream("prompt-templates.json")!!
            .bufferedReader(Charsets.UTF_8).readText()
        return PromptBuilder(PromptTemplates.fromJson(JSONObject(raw)))
    }

    @Test
    fun sendMessageStreamsThinkingAndClickableCitations() = runTest {
        val engine = FakeLlmEngine(
            tokens = listOf("<think>Đang kiểm tra nguồn</think>", "Thời hạn là ", "24 tháng [Nguồn #1].")
        )
        engine.loadModel("localmind-v2.gguf", 4096, 6)
        val vm = ChatViewModel(
            engine = engine,
            promptBuilder = buildPromptBuilder(),
            scope = this,
            retrieveChunks = { _, _ ->
                listOf(DocumentChunk("c1", "d1", "hop_dong.pdf", 0, "Bảo hành 24 tháng.", "bao hanh 24 thang.", pageNumber = 4))
            },
            streamingBatchMs = 0L
        )
        vm.toggleThinking()
        vm.sendMessage("Thời hạn bảo hành?")
        advanceUntilIdle()

        val state = vm.uiState.value
        assertFalse(state.isGenerating)
        assertEquals(2, state.messages.size)
        val aiMsg = state.messages.last()
        assertEquals("Đang kiểm tra nguồn", aiMsg.thinkingText)
        assertEquals("Thời hạn là 24 tháng [Nguồn #1].", aiMsg.visibleText)
        assertEquals(1, aiMsg.citations.size)
        assertEquals("hop_dong.pdf", aiMsg.citations.first().sourceName)
        assertEquals(4, aiMsg.citations.first().pageNumber)
        assertTrue(state.lastTps > 0.0)

        vm.selectCitation(aiMsg.citations.first())
        assertNotNull(vm.uiState.value.selectedCitation)
    }

    @Test
    fun stopGenerationPreservesPartialTextAndReturnsToIdle() = runTest {
        val engine = FakeLlmEngine(
            tokens = (1..20).map { "chữ$it " },
            tokenDelayMs = 10L
        )
        engine.loadModel("localmind-v2.gguf", 4096, 6)
        val vm = ChatViewModel(
            engine = engine,
            promptBuilder = buildPromptBuilder(),
            scope = this,
            streamingBatchMs = 0L
        )
        vm.sendMessage("Kể dài")
        testScheduler.advanceTimeBy(35L)
        vm.stopGeneration()
        advanceUntilIdle()

        val aiMsg = vm.uiState.value.messages.last()
        assertFalse(vm.uiState.value.isGenerating)
        assertTrue(aiMsg.wasCancelled)
        assertTrue(aiMsg.visibleText.contains("chữ1"))
    }

    @Test
    fun thinkingOffHidesThinkBlockAndFlagsEmptyKnowledgeBase() = runTest {
        val engine = FakeLlmEngine(
            tokens = listOf("<think>Phân tích</think>", "Chưa có tài liệu.")
        )
        engine.loadModel("localmind-v2.gguf", 4096, 4)
        val vm = ChatViewModel(
            engine = engine,
            promptBuilder = buildPromptBuilder(),
            scope = this,
            retrieveChunks = { _, _ -> emptyList() },
            hasDocuments = { false },
            streamingBatchMs = 0L
        )
        vm.sendMessage("tóm tắt tài liệu")
        advanceUntilIdle()

        val aiMsg = vm.uiState.value.messages.last()
        assertEquals(null, aiMsg.thinkingText)
        assertEquals("Chưa có tài liệu.", aiMsg.visibleText)
        assertTrue(engine.lastPrompt.contains("TRỐNG"))
    }

    @Test
    fun persistenceCallbacksRestoreMessagesAndClearAll() = runTest {
        val saved = mutableListOf<ChatMessageUi>()
        var cleared = false
        val engine = FakeLlmEngine(tokens = listOf("Xin chào bạn!"))
        engine.loadModel("localmind-0.6b.gguf", 2048, 4)
        val vm = ChatViewModel(
            engine = engine,
            promptBuilder = buildPromptBuilder(),
            scope = this,
            streamingBatchMs = 0L,
            onPersistMessage = { msg, _ -> saved.add(msg) },
            onClearPersistedMessages = { cleared = true }
        )
        vm.sendMessage("Chào")
        advanceUntilIdle()
        assertEquals(2, saved.size)

        val citation = ChatCitation(1, "hd.pdf", 3, "Điều 1", "Bảo hành 24 tháng")
        val encoded = ChatCitationCodec.encode(listOf(citation))
        val decoded = ChatCitationCodec.decode(encoded)
        assertEquals(listOf(citation), decoded)

        val vm2 = ChatViewModel(engine = engine, promptBuilder = buildPromptBuilder(), scope = this)
        vm2.restoreMessages(listOf(saved.first().copy(citations = persistentListOf(citation))))
        assertEquals(1, vm2.uiState.value.messages.size)
        assertEquals(1, vm2.uiState.value.messages.first().citations.size)

        vm.clearChat()
        advanceUntilIdle()
        assertTrue(cleared)
        assertTrue(vm.uiState.value.messages.isEmpty())
    }

    @Test
    fun stopDuringRetrieveRemovesPlaceholderAndFocusDocumentSetsScope() = runTest {
        val gate = CompletableDeferred<Unit>()
        val engine = FakeLlmEngine()
        engine.loadModel("localmind-0.6b.gguf", 2048, 4)
        val vm = ChatViewModel(
            engine = engine,
            promptBuilder = buildPromptBuilder(),
            scope = this,
            retrieveChunks = { _, _ ->
                gate.await()
                emptyList()
            }
        )
        vm.focusDocument("doc-42", "Hợp đồng thuê")
        assertEquals(RagScope.SelectedDocs(setOf("doc-42")), vm.uiState.value.ragScope)
        assertEquals("Hợp đồng thuê", vm.uiState.value.focusedDocumentTitle)

        vm.sendMessage("Đọc giúp tôi")
        vm.stopGeneration()
        gate.complete(Unit)
        advanceUntilIdle()

        assertFalse(vm.uiState.value.isGenerating)
        // Only the user message remains — empty assistant placeholder was removed
        assertEquals(1, vm.uiState.value.messages.size)
        assertTrue(vm.uiState.value.messages.first().isUser)

        vm.clearDocumentFocus()
        assertEquals(RagScope.All, vm.uiState.value.ragScope)
        assertNull(vm.uiState.value.focusedDocumentTitle)
    }
}
