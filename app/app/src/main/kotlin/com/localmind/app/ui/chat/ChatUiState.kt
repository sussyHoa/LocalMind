package com.localmind.app.ui.chat

import androidx.compose.runtime.Immutable
import com.localmind.app.domain.RagScope
import kotlinx.collections.immutable.ImmutableList
import kotlinx.collections.immutable.persistentListOf
import org.json.JSONArray
import org.json.JSONObject

@Immutable
data class ChatCitation(
    val index: Int,
    val sourceName: String,
    val pageNumber: Int?,
    val headingPath: String?,
    val excerpt: String
)

object ChatCitationCodec {
    fun encode(citations: List<ChatCitation>): String {
        val arr = JSONArray()
        for (c in citations) {
            val obj = JSONObject()
                .put("index", c.index)
                .put("source_name", c.sourceName)
                .put("page_number", c.pageNumber ?: JSONObject.NULL)
                .put("heading_path", c.headingPath ?: JSONObject.NULL)
                .put("excerpt", c.excerpt)
            arr.put(obj)
        }
        return arr.toString()
    }

    fun decode(rawJson: String?): List<ChatCitation> {
        if (rawJson.isNullOrBlank()) return emptyList()
        return runCatching {
            val arr = JSONArray(rawJson)
            (0 until arr.length()).map { i ->
                val o = arr.getJSONObject(i)
                ChatCitation(
                    index = o.getInt("index"),
                    sourceName = o.optString("source_name", ""),
                    pageNumber = if (o.isNull("page_number")) null else o.getInt("page_number"),
                    headingPath = if (o.isNull("heading_path")) null else o.optString("heading_path"),
                    excerpt = o.optString("excerpt", "")
                )
            }
        }.getOrDefault(emptyList())
    }
}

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
    val activeModelLabel: String = "Chưa có trợ lý AI",
    val isModelLoaded: Boolean = false,
    val lastTps: Double = 0.0,
    val lastTtftMs: Long = 0L,
    val ramUsageMb: Double = 0.0,
    val language: String = "vi",
    val thinkingEnabled: Boolean = false,
    val ragEnabled: Boolean = true,
    val ragScope: RagScope = RagScope.All,
    val focusedDocumentTitle: String? = null,
    val selectedCitation: ChatCitation? = null,
    val errorBanner: String? = null
)
