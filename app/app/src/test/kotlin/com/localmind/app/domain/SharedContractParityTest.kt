package com.localmind.app.domain

import java.text.Normalizer
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SharedContractParityTest {

    private fun readSharedJson(name: String): JSONObject {
        val stream = javaClass.classLoader!!.getResourceAsStream(name)
            ?: error("Missing shared resource: $name")
        return JSONObject(stream.bufferedReader(Charsets.UTF_8).readText())
    }

    @Test
    fun vietnameseNormalizerMatchesAllGoldenFixturesAndNfcNfdParity() {
        val fixtures = readSharedJson("golden-fixtures.json")
        val cases = fixtures.getJSONArray("normalization_cases")
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val input = c.getString("input")
            val expected = c.getString("expected")
            assertEquals(expected, VietnameseNormalizer.normalize(input))
            val nfd = Normalizer.normalize(input, Normalizer.Form.NFD)
            assertEquals(expected, VietnameseNormalizer.normalize(nfd))
        }
    }

    @Test
    fun documentChunkerMatchesGoldenFixturesAndNormalizesNfdBeforeSizing() {
        val config = ChunkingConfig.fromJson(readSharedJson("chunking-config.json"))
        val fixtures = readSharedJson("golden-fixtures.json")
        val cases = fixtures.getJSONArray("chunking_cases")
        val chunker = DocumentChunker(config)

        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val chunks = chunker.chunk(
                text = c.getString("text"),
                sourceName = c.getString("source_name"),
                documentId = c.getString("document_id"),
                pageNumber = if (c.has("page_number")) c.getInt("page_number") else null,
                headingPath = if (c.has("heading_path")) c.getString("heading_path") else null
            )
            assertEquals(c.getInt("expected_chunk_count"), chunks.size)
            assertTrue(chunks[0].contentRaw.contains(c.getString("must_contain")))
        }

        val longNfc = "Tiếng Việt có dấu rất dài. ".repeat(35).trim()
        val longNfd = Normalizer.normalize(longNfc, Normalizer.Form.NFD)
        val cNfc = chunker.chunk(longNfc, "a.pdf", "d1")
        val cNfd = chunker.chunk(longNfd, "a.pdf", "d1")
        assertEquals(cNfc.size, cNfd.size)
        assertEquals(cNfc[0].contentRaw, cNfd[0].contentRaw)
        assertTrue(Normalizer.isNormalized(cNfd[0].contentRaw, Normalizer.Form.NFC))
    }

    @Test
    fun promptBuilderMatchesGoldenFixturesAndAutoDetectsEnglish() {
        val templates = PromptTemplates.fromJson(readSharedJson("prompt-templates.json"))
        val builder = PromptBuilder(templates)
        val fixtures = readSharedJson("golden-fixtures.json")
        val cases = fixtures.getJSONArray("prompt_cases")

        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val rawChunks = c.getJSONArray("chunks")
            val chunks = (0 until rawChunks.length()).map { idx ->
                val obj = rawChunks.getJSONObject(idx)
                DocumentChunk(
                    chunkId = "c$idx",
                    documentId = "d1",
                    sourceName = obj.getString("source_name"),
                    chunkIndex = idx,
                    contentRaw = obj.getString("content_raw"),
                    contentNormalized = VietnameseNormalizer.normalize(obj.getString("content_raw")),
                    pageNumber = if (obj.has("page_number")) obj.getInt("page_number") else null,
                    headingPath = if (obj.has("heading_path")) obj.getString("heading_path") else null
                )
            }
            val messages = builder.buildRagMessages(
                query = c.getString("query"),
                chunks = chunks,
                language = c.getString("language"),
                thinking = c.getBoolean("thinking")
            )
            assertTrue(messages[1].content.contains(c.getString("expected_header")))
            assertTrue(messages[1].content.contains(c.getString("expected_think_control")))
        }

        val autoChunk = listOf(DocumentChunk("c0", "d1", "guide.md", 0, "Battery lasts 18 hours.", "battery lasts 18 hours."))
        val autoMsgs = builder.buildRagMessages(
            query = "How long does the battery last on one charge?",
            chunks = autoChunk,
            language = "auto",
            thinking = false
        )
        assertTrue(autoMsgs[1].content.contains("[Source #1 | guide.md]"))
    }

    @Test
    fun thinkingCitationParserExtractsThinkingAndFiltersOutOfBoundsIndices() {
        val raw = "<think>Phân tích kỹ đoạn 1 và 2</think>Thời hạn là 24 tháng [Nguồn #1] và [Nguồn #9] [Nguồn #0]."
        val parsed = ThinkingCitationParser.parse(raw, numChunks = 2)
        assertEquals("Phân tích kỹ đoạn 1 và 2", parsed.thinkingText)
        assertEquals("Thời hạn là 24 tháng [Nguồn #1] và [Nguồn #9] [Nguồn #0].", parsed.visibleText)
        assertEquals(listOf(1), parsed.validCitationIndices)
    }

    @Test
    fun thinkingCitationParserSupportsExtendedMetaCitationFormat() {
        val parsed = ThinkingCitationParser.parse("Giá thuê 8 triệu [Nguồn #1 | hop_dong.pdf | trang 1].", numChunks = 1)
        assertEquals(listOf(1), parsed.validCitationIndices)
    }

    @Test
    fun promptBuilderUsesGeneralSystemPromptWhenNoChunksProvided() {
        val templates = PromptTemplates.fromJson(readSharedJson("prompt-templates.json"))
        val builder = PromptBuilder(templates)
        val msgs = builder.buildRagMessages("Xin chào, bạn là ai?", chunks = emptyList(), language = "vi", thinking = false)
        assertTrue("General chat must not tell model to refuse without documents", !msgs[0].content.contains("Chỉ trả lời dựa trên các đoạn tài liệu"))
    }
}
