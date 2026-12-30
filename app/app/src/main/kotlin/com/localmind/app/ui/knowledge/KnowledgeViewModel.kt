package com.localmind.app.ui.knowledge

import com.localmind.app.data.parser.MarkdownDocumentParser
import com.localmind.app.data.parser.ParseResult
import com.localmind.app.domain.DocumentChunk
import com.localmind.app.domain.DocumentChunker
import java.util.UUID
import kotlinx.collections.immutable.ImmutableList
import kotlinx.collections.immutable.persistentListOf
import kotlinx.collections.immutable.toImmutableList
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

data class KnowledgeItemUi(
    val documentId: String,
    val title: String,
    val sourceName: String,
    val isNote: Boolean,
    val pageCount: Int,
    val chunkCount: Int,
    val status: String
)

data class KnowledgeUiState(
    val items: ImmutableList<KnowledgeItemUi> = persistentListOf(),
    val searchQuery: String = "",
    val statusMessage: String? = null,
    val isIndexing: Boolean = false
)

class KnowledgeViewModel(
    private val chunker: DocumentChunker = DocumentChunker(),
    private val onPersistIndexed: suspend (KnowledgeItemUi, List<DocumentChunk>, String) -> Unit = { _, _, _ -> }
) {
    private val _uiState = MutableStateFlow(KnowledgeUiState())
    val uiState: StateFlow<KnowledgeUiState> = _uiState.asStateFlow()

    private val mdParser = MarkdownDocumentParser(chunker)

    fun setItems(list: List<KnowledgeItemUi>) {
        _uiState.update { it.copy(items = list.toImmutableList()) }
    }

    fun updateSearch(query: String) {
        _uiState.update { it.copy(searchQuery = query) }
    }

    fun dismissStatus() {
        _uiState.update { it.copy(statusMessage = null) }
    }

    suspend fun saveMarkdownNote(title: String, body: String, existingId: String? = null): ParseResult {
        val docId = existingId ?: "note-${UUID.randomUUID()}"
        val cleanTitle = title.trim().ifEmpty { "Ghi chú không tên" }
        val fileName = "${cleanTitle.lowercase().replace(Regex("\\s+"), "_")}.md"
        _uiState.update { it.copy(isIndexing = true) }
        val result = mdParser.parseContent(body, documentId = docId, sourceName = fileName)
        when (result) {
            is ParseResult.Success -> {
                val item = KnowledgeItemUi(
                    documentId = docId,
                    title = cleanTitle,
                    sourceName = fileName,
                    isNote = true,
                    pageCount = 1,
                    chunkCount = result.chunks.size,
                    status = "Đã lập chỉ mục"
                )
                onPersistIndexed(item, result.chunks, body)
                val updated = _uiState.value.items.filterNot { it.documentId == docId } + item
                _uiState.update {
                    it.copy(
                        items = updated.toImmutableList(),
                        isIndexing = false,
                        statusMessage = "Đã lưu ghi chú (${result.chunks.size} đoạn)."
                    )
                }
            }
            ParseResult.NoExtractableText -> {
                _uiState.update {
                    it.copy(isIndexing = false, statusMessage = "Ghi chú đang trống.")
                }
            }
            is ParseResult.Error -> {
                _uiState.update {
                    it.copy(isIndexing = false, statusMessage = result.message)
                }
            }
        }
        return result
    }

    fun reportScannedPdfNotice(fileName: String) {
        _uiState.update {
            it.copy(
                isIndexing = false,
                statusMessage = "$fileName không có lớp văn bản (PDF dạng ảnh scan). OCR chưa nằm trong bản v1."
            )
        }
    }

    fun filteredItems(): List<KnowledgeItemUi> {
        val q = _uiState.value.searchQuery.trim().lowercase()
        return if (q.isEmpty()) _uiState.value.items
        else _uiState.value.items.filter {
            it.title.lowercase().contains(q) || it.sourceName.lowercase().contains(q)
        }
    }
}
