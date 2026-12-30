package com.localmind.app.ui.chat

import com.localmind.app.domain.ChatPromptMessage
import com.localmind.app.domain.DocumentChunk
import com.localmind.app.domain.PromptBuilder
import com.localmind.app.domain.RagScope
import com.localmind.app.domain.ThinkingCitationParser
import com.localmind.app.inference.GenerationEvent
import com.localmind.app.inference.LlmEngine
import java.util.UUID
import kotlinx.collections.immutable.toImmutableList
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

class ChatViewModel(
    private val engine: LlmEngine,
    private val promptBuilder: PromptBuilder,
    private val scope: CoroutineScope,
    private val retrieveChunks: suspend (query: String, ragScope: RagScope) -> List<DocumentChunk> = { _, _ -> emptyList() },
    private val hasDocuments: suspend () -> Boolean = { true },
    private val ramProvider: () -> Double = { 0.0 },
    private val streamingBatchMs: Long = 40L,
    private val onPersistMessage: suspend (ChatMessageUi, Long) -> Unit = { _, _ -> },
    private val onClearPersistedMessages: suspend () -> Unit = {}
) {
    private val _uiState = MutableStateFlow(ChatUiState(isModelLoaded = engine.isLoaded))
    val uiState: StateFlow<ChatUiState> = _uiState.asStateFlow()

    private var activeGenJob: Job? = null
    @Volatile
    private var stopRequested: Boolean = false
    @Volatile
    private var maxContextCharsProvider: () -> Int = { 4400 }

    fun setMaxContextCharsProvider(provider: () -> Int) {
        maxContextCharsProvider = provider
    }

    fun restoreMessages(saved: List<ChatMessageUi>) {
        if (saved.isEmpty()) return
        _uiState.update { st ->
            if (st.messages.isEmpty()) st.copy(messages = saved.toImmutableList()) else st
        }
    }

    fun setActiveModel(label: String, isLoaded: Boolean) {
        _uiState.update {
            it.copy(
                activeModelLabel = label,
                isModelLoaded = isLoaded,
                ramUsageMb = ramProvider(),
                errorBanner = if (isLoaded) null else it.errorBanner
            )
        }
    }

    fun setLanguage(lang: String) {
        _uiState.update { it.copy(language = lang) }
    }

    fun toggleThinking() {
        _uiState.update { it.copy(thinkingEnabled = !it.thinkingEnabled) }
    }

    fun toggleRag() {
        _uiState.update {
            val nextRag = !it.ragEnabled
            it.copy(
                ragEnabled = nextRag,
                ragScope = if (nextRag) it.ragScope else RagScope.All,
                focusedDocumentTitle = if (nextRag) it.focusedDocumentTitle else null
            )
        }
    }

    fun setRagScope(ragScope: RagScope) {
        _uiState.update { it.copy(ragScope = ragScope) }
    }

    fun focusDocument(documentId: String, title: String) {
        _uiState.update {
            it.copy(
                ragEnabled = true,
                ragScope = RagScope.SelectedDocs(setOf(documentId)),
                focusedDocumentTitle = title
            )
        }
    }

    fun clearDocumentFocus() {
        _uiState.update {
            it.copy(ragScope = RagScope.All, focusedDocumentTitle = null)
        }
    }

    fun selectCitation(citation: ChatCitation?) {
        _uiState.update { it.copy(selectedCitation = citation) }
    }

    fun clearError() {
        _uiState.update { it.copy(errorBanner = null) }
    }

    fun clearChat() {
        stopGeneration()
        val prev = activeGenJob
        scope.launch {
            prev?.join()
            engine.clearContext()
            runCatching { onClearPersistedMessages() }
            _uiState.update { it.copy(messages = emptyList<ChatMessageUi>().toImmutableList()) }
        }
    }

    fun sendQuickAction(action: String) {
        val prompt = when (action) {
            "summarize" -> if (_uiState.value.language == "en") "Summarize the key points from my documents." else "Hãy tóm tắt ngắn gọn các ý chính từ tài liệu."
            "key_points" -> if (_uiState.value.language == "en") "Extract the 5 most important bullet points." else "Rút ra 5 ý quan trọng nhất."
            "quiz" -> if (_uiState.value.language == "en") "Create 3 review questions with short answers." else "Tạo 3 câu hỏi ôn tập kèm đáp án ngắn gọn."
            "translate" -> if (_uiState.value.language == "en") "Translate the latest answer to Vietnamese." else "Dịch câu trả lời gần nhất sang tiếng Anh."
            else -> action
        }
        sendMessage(prompt)
    }

    fun sendMessage(rawQuery: String) {
        val query = rawQuery.trim()
        if (query.isEmpty() || _uiState.value.isGenerating) return
        if (!engine.isLoaded) {
            _uiState.update { it.copy(errorBanner = "Chưa có trợ lý AI đang hoạt động. Hãy tải gói gọn nhẹ (378 MB) ở ngay bên dưới.") }
            return
        }

        val current = _uiState.value
        val nowMs = System.currentTimeMillis()
        val userMsg = ChatMessageUi(id = UUID.randomUUID().toString(), isUser = true, visibleText = query)
        val assistantId = UUID.randomUUID().toString()
        val placeholder = ChatMessageUi(id = assistantId, isUser = false, visibleText = "")

        val history = current.messages
            .filter { it.visibleText.isNotBlank() }
            .takeLast(8)
            .map { ChatPromptMessage(if (it.isUser) "user" else "assistant", it.visibleText) }

        _uiState.update {
            it.copy(
                messages = (it.messages + userMsg + placeholder).toImmutableList(),
                isGenerating = true,
                errorBanner = null
            )
        }

        stopRequested = false
        activeGenJob = scope.launch {
            runCatching { onPersistMessage(userMsg, nowMs) }

            val chunks = if (current.ragEnabled) {
                try {
                    retrieveChunks(query, current.ragScope)
                } catch (e: Exception) {
                    _uiState.update { it.copy(errorBanner = "Không tìm được tài liệu: ${e.message}") }
                    emptyList()
                }
            } else emptyList()

            if (stopRequested) {
                // Remove empty placeholder so bubble never stays stuck on "Đang suy nghĩ..."
                _uiState.update { st ->
                    st.copy(
                        messages = st.messages.filterNot { it.id == assistantId }.toImmutableList(),
                        isGenerating = false
                    )
                }
                return@launch
            }

            val anyDocs = if (current.ragEnabled && chunks.isEmpty()) {
                runCatching { hasDocuments() }.getOrDefault(false)
            } else true

            val promptMsgs = promptBuilder.buildRagMessages(
                query = query,
                chunks = chunks,
                language = current.language,
                thinking = current.thinkingEnabled,
                maxContextChars = maxContextCharsProvider(),
                historyTurns = history,
                ragRequestedButEmpty = current.ragEnabled && chunks.isEmpty() && !anyDocs
            )
            val formatted = promptBuilder.formatQwen3ChatPrompt(promptMsgs, thinking = current.thinkingEnabled)
            val buffer = StringBuilder()
            var lastUiPush = 0L

            fun buildAssistantMsg(
                finalMetrics: Pair<Double, Long>? = null,
                cancelled: Boolean = false
            ): ChatMessageUi {
                val parsed = ThinkingCitationParser.parse(buffer.toString(), chunks.size)
                val effectiveVisible = if (!current.thinkingEnabled && parsed.visibleText.isBlank() && !parsed.thinkingText.isNullOrBlank()) {
                    parsed.thinkingText
                } else {
                    parsed.visibleText
                }
                val effectiveThinking = if (current.thinkingEnabled) parsed.thinkingText else null
                val citations = parsed.validCitationIndices.mapNotNull { idx ->
                    chunks.getOrNull(idx - 1)?.let { ch ->
                        ChatCitation(
                            index = idx,
                            sourceName = ch.sourceName,
                            pageNumber = ch.pageNumber,
                            headingPath = ch.headingPath,
                            excerpt = ch.contentRaw
                        )
                    }
                }.toImmutableList()

                return ChatMessageUi(
                    id = assistantId,
                    isUser = false,
                    visibleText = effectiveVisible,
                    thinkingText = effectiveThinking,
                    citations = citations,
                    generationTps = finalMetrics?.first,
                    ttftMs = finalMetrics?.second,
                    wasCancelled = cancelled
                )
            }

            fun pushUpdate(
                finalMetrics: Pair<Double, Long>? = null,
                cancelled: Boolean = false
            ): ChatMessageUi {
                val nextMsg = buildAssistantMsg(finalMetrics, cancelled)
                _uiState.update { st ->
                    val updatedMsgs = st.messages.map { m ->
                        if (m.id == assistantId) {
                            nextMsg.copy(
                                generationTps = finalMetrics?.first ?: m.generationTps,
                                ttftMs = finalMetrics?.second ?: m.ttftMs
                            )
                        } else m
                    }.toImmutableList()
                    st.copy(
                        messages = updatedMsgs,
                        lastTps = finalMetrics?.first ?: st.lastTps,
                        lastTtftMs = finalMetrics?.second ?: st.lastTtftMs,
                        ramUsageMb = ramProvider()
                    )
                }
                return nextMsg
            }

            try {
                engine.generateStream(formatted).collect { event ->
                    when (event) {
                        is GenerationEvent.Token -> {
                            buffer.append(event.text)
                            val now = System.currentTimeMillis()
                            if (streamingBatchMs <= 0L || now - lastUiPush >= streamingBatchMs) {
                                lastUiPush = now
                                pushUpdate()
                            }
                        }
                        is GenerationEvent.Done -> {
                            val finalMsg = pushUpdate(
                                finalMetrics = event.metrics.generationTps to event.metrics.ttftMs,
                                cancelled = false
                            )
                            if (finalMsg.visibleText.isNotBlank()) {
                                runCatching { onPersistMessage(finalMsg, nowMs + 1L) }
                            }
                            _uiState.update { it.copy(isGenerating = false) }
                        }
                        is GenerationEvent.Cancelled -> {
                            val finalMsg = pushUpdate(
                                finalMetrics = event.metrics.generationTps to event.metrics.ttftMs,
                                cancelled = true
                            )
                            if (finalMsg.visibleText.isNotBlank()) {
                                runCatching { onPersistMessage(finalMsg, nowMs + 1L) }
                            }
                            _uiState.update { it.copy(isGenerating = false) }
                        }
                        is GenerationEvent.Error -> {
                            pushUpdate(cancelled = false)
                            _uiState.update { it.copy(isGenerating = false, errorBanner = event.message) }
                        }
                    }
                }
            } finally {
                _uiState.update { it.copy(isGenerating = false) }
            }
        }
    }

    fun stopGeneration() {
        stopRequested = true
        engine.cancelGeneration()
    }
}
