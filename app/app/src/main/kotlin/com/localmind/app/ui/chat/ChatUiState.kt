package com.localmind.app.ui.chat

import androidx.compose.runtime.Immutable
import com.localmind.app.domain.DocumentChunk
import com.localmind.app.domain.RagScope
import kotlinx.collections.immutable.ImmutableList
import kotlinx.collections.immutable.persistentListOf

@Immutable
data class ChatCitation(
    val index: Int,
    val sourceName: String,
    val pageNumber: Int?,
    val headingPath: String?,
    val excerpt: String
)

@Immutable
data class ChatMessageUi(
    val id: String,
    val isUser: Boolean,
    val visibleText: String,
    val thinkingText: String? = null,
    val citations: ImmutableList<ChatCitation> = persistentListOf(),
    val generationTps: Double? = null,
    val ttftMs: Long? = null,
    val wasCancelled: Boolean = false
)

@Immutable
data class ChatUiState(
    val messages: ImmutableList<ChatMessageUi> = persistentListOf(),
    val isGenerating: Boolean = false,
    val activeModelLabel: String = "Chưa nạp model",
    val isModelLoaded: Boolean = false,
    val lastTps: Double = 0.0,
    val lastTtftMs: Long = 0L,
    val ramUsageMb: Double = 0.0,
    val language: String = "vi",
    val thinkingEnabled: Boolean = false,
    val ragEnabled: Boolean = true,
    val ragScope: RagScope = RagScope.All,
    val selectedCitation: ChatCitation? = null,
    val errorBanner: String? = null
)
