package com.localmind.app.data.parser

import com.localmind.app.domain.DocumentChunk
import com.localmind.app.domain.DocumentChunker

sealed class ParseResult {
    data class Success(val chunks: List<DocumentChunk>, val pageCount: Int) : ParseResult()
    data object NoExtractableText : ParseResult()
    data class Error(val message: String) : ParseResult()
}

interface DocumentParser {
    val supportedExtensions: Set<String>
}

class TxtDocumentParser(private val chunker: DocumentChunker) : DocumentParser {
    override val supportedExtensions: Set<String> = setOf("txt")

    fun parseContent(content: String, documentId: String, sourceName: String): ParseResult {
        if (content.isBlank()) return ParseResult.NoExtractableText
        val chunks = chunker.chunk(content, sourceName = sourceName, documentId = documentId, pageNumber = 1)
        return if (chunks.isEmpty()) ParseResult.NoExtractableText else ParseResult.Success(chunks, 1)
    }
}

class MarkdownDocumentParser(private val chunker: DocumentChunker) : DocumentParser {
    override val supportedExtensions: Set<String> = setOf("md", "markdown")

    private val headingRe = Regex("^(#{1,3})\\s+(.+)$")

    fun parseContent(content: String, documentId: String, sourceName: String): ParseResult {
        if (content.isBlank()) return ParseResult.NoExtractableText
        val sections = mutableListOf<Pair<String?, StringBuilder>>()
        val breadcrumbs = mutableListOf<String>()
        var current = StringBuilder()
        var currentHeading: String? = null

        for (line in content.lineSequence()) {
            val match = headingRe.find(line.trim())
            if (match != null) {
                if (current.isNotBlank()) {
                    sections.add(currentHeading to current)
                    current = StringBuilder()
                }
                val level = match.groupValues[1].length
                val title = match.groupValues[2].trim()
                while (breadcrumbs.size >= level) breadcrumbs.removeAt(breadcrumbs.lastIndex)
                breadcrumbs.add(title)
                currentHeading = breadcrumbs.joinToString(" > ")
            } else {
                current.append(line).append('\n')
            }
        }
        if (current.isNotBlank()) sections.add(currentHeading to current)

        val allChunks = mutableListOf<DocumentChunk>()
        var nextIdx = 0
        for ((heading, body) in sections) {
            val sectionChunks = chunker.chunk(
                text = body.toString(),
                sourceName = sourceName,
                documentId = documentId,
                pageNumber = 1,
                headingPath = heading
            )
            for (ch in sectionChunks) {
                allChunks.add(ch.copy(chunkId = "$documentId-md-$nextIdx", chunkIndex = nextIdx))
                nextIdx++
            }
        }
        return if (allChunks.isEmpty()) ParseResult.NoExtractableText else ParseResult.Success(allChunks, 1)
    }
}

class PdfDocumentParser(
    private val chunker: DocumentChunker,
    private val pageTextExtractor: () -> List<String>
) : DocumentParser {
    override val supportedExtensions: Set<String> = setOf("pdf")

    fun parsePages(documentId: String, sourceName: String): ParseResult {
        return try {
            val pages = pageTextExtractor()
            if (pages.isEmpty() || pages.all { it.isBlank() }) {
                return ParseResult.NoExtractableText
            }
            val allChunks = mutableListOf<DocumentChunk>()
            var globalIdx = 0
            pages.forEachIndexed { pageIdx, text ->
                if (text.isNotBlank()) {
                    val pageChunks = chunker.chunk(
                        text = text,
                        sourceName = sourceName,
                        documentId = documentId,
                        pageNumber = pageIdx + 1
                    )
                    for (ch in pageChunks) {
                        allChunks.add(ch.copy(chunkIndex = globalIdx++))
                    }
                }
            }
            if (allChunks.isEmpty()) ParseResult.NoExtractableText else ParseResult.Success(allChunks, pages.size)
        } catch (e: Exception) {
            ParseResult.Error(e.message ?: "Không thể đọc file PDF.")
        }
    }
}
