package com.localmind.app.domain

import com.localmind.app.core.DeviceTier
import com.localmind.app.data.parser.MarkdownDocumentParser
import com.localmind.app.data.parser.ParseResult
import com.localmind.app.data.parser.PdfDocumentParser
import com.localmind.app.data.parser.TxtDocumentParser
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RagAndParserTest {

    @Test
    fun ftsQuerySanitizerEscapesDangerousOperators() {
        assertEquals("\"C++\" \"2026\"", FtsQuerySanitizer.sanitize("C++ (2026)"))
        assertEquals("\"foo\" \"bar\"", FtsQuerySanitizer.sanitize("foo* -bar"))
        assertEquals("\"hello\" \"world\"", FtsQuerySanitizer.sanitize("hello AND NOT OR \"world\""))
        assertEquals("", FtsQuerySanitizer.sanitize("  *** () : \"\" +++  "))
    }

    @Test
    fun ftsOrSanitizerStripsMetaStopwordsForFallback() {
        assertEquals("", FtsQuerySanitizer.sanitizeOrQuery("tóm tắt ý chính trong tài liệu"))
        assertEquals("", FtsQuerySanitizer.sanitizeOrQuery("tài liệu vừa tóm tắt tên gì vậy"))
        assertEquals(
            "\"dieu\" OR \"khoan\" OR \"bao\" OR \"hanh\" OR \"24\" OR \"thang\"",
            FtsQuerySanitizer.sanitizeOrQuery("tóm tắt điều khoản bảo hành 24 tháng")
        )
    }

    @Test
    fun isDocumentMetaQueryDistinguishesDocumentRequestsFromCasualChat() {
        assertTrue(FtsQuerySanitizer.isDocumentMetaQuery("tóm tắt ý chính trong tài liệu"))
        assertTrue(FtsQuerySanitizer.isDocumentMetaQuery("tài liệu vừa tóm tắt tên gì vậy"))
        assertTrue(FtsQuerySanitizer.isDocumentMetaQuery("summarize this pdf please"))
        assertFalse(FtsQuerySanitizer.isDocumentMetaQuery("xin chào bạn"))
        assertFalse(FtsQuerySanitizer.isDocumentMetaQuery("2 + 2 bằng mấy"))
    }

    @Test
    fun markdownParserPreservesHeadingBreadcrumbs() {
        val md = """
            # Hợp đồng 2026
            Phần mở đầu.
            ## Điều 1: Bảo hành
            Thời hạn bảo hành là 24 tháng.
        """.trimIndent()
        val parser = MarkdownDocumentParser(DocumentChunker())
        val result = parser.parseContent(md, documentId = "doc-md", sourceName = "hd.md")
        assertTrue(result is ParseResult.Success)
        val chunks = (result as ParseResult.Success).chunks
        assertTrue(chunks.any { it.headingPath?.contains("Hợp đồng 2026") == true && it.headingPath?.contains("Điều 1") == true })
    }

    @Test
    fun pdfParserReturnsNoExtractableTextOnScannedEmptyPages() {
        val emptyExtractor = PdfDocumentParser(
            chunker = DocumentChunker(),
            pageTextExtractor = { listOf("   ", "\n\n") }
        )
        val result = emptyExtractor.parsePages(documentId = "doc-scan", sourceName = "scan.pdf")
        assertTrue(result is ParseResult.NoExtractableText)
    }

    @Test
    fun txtParserChunksUtf8Content() {
        val parser = TxtDocumentParser(DocumentChunker())
        val result = parser.parseContent("Ghi chú ngắn về OPPO Find X9.", documentId = "d-txt", sourceName = "note.txt")
        assertTrue(result is ParseResult.Success)
        assertEquals(1, (result as ParseResult.Success).chunks.size)
    }

    @Test
    fun hybridRagRetrieverUsesRrfAndRespectsTierAndScope() {
        val c1 = DocumentChunk("c1", "note-1", "note.md", 0, "Thời hạn bảo hành 24 tháng.", "thoi han bao hanh 24 thang.")
        val c2 = DocumentChunk("c2", "pdf-1", "hd.pdf", 0, "Điều khoản thanh toán trong 30 ngày.", "dieu khoan thanh toan trong 30 ngay.")
        val c3 = DocumentChunk("c3", "pdf-1", "hd.pdf", 1, "Bảo hành pin 12 tháng.", "bao hanh pin 12 thang.")

        val candidates = listOf(
            IndexedChunk(c1, isNote = true, embedding = floatArrayOf(0.9f, 0.1f)),
            IndexedChunk(c2, isNote = false, embedding = floatArrayOf(0.1f, 0.9f)),
            IndexedChunk(c3, isNote = false, embedding = floatArrayOf(0.85f, 0.15f))
        )

        val retriever = HybridRagRetriever()
        val ftsOnly = retriever.fuseAndSelect(
            ftsRanked = listOf(c3, c1),
            vectorRanked = emptyList(),
            allCandidates = candidates,
            tier = DeviceTier.ENTRY_4GB,
            scope = RagScope.All,
            maxContextChars = 4000
        )
        assertEquals(listOf("c3", "c1"), ftsOnly.map { it.chunkId })

        val hybridNotesOnly = retriever.fuseAndSelect(
            ftsRanked = listOf(c3, c1),
            vectorRanked = listOf(c1, c3),
            allCandidates = candidates,
            tier = DeviceTier.MAINSTREAM_8GB,
            scope = RagScope.NotesOnly,
            maxContextChars = 4000
        )
        assertEquals(listOf("c1"), hybridNotesOnly.map { it.chunkId })
        assertFalse(hybridNotesOnly.any { it.documentId == "pdf-1" })

        val selected = retriever.fuseAndSelect(
            ftsRanked = listOf(c1, c2, c3),
            vectorRanked = listOf(c2, c1),
            allCandidates = candidates,
            tier = DeviceTier.FLAGSHIP_12GB_PLUS,
            scope = RagScope.SelectedDocs(setOf("pdf-1")),
            maxContextChars = 4000
        )
        assertTrue(selected.all { it.documentId == "pdf-1" })
        assertEquals("c2", selected.first().chunkId)
    }
}
