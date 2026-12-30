package com.localmind.app.domain

import java.text.Normalizer

data class ParsedAssistantResponse(
    val thinkingText: String?,
    val visibleText: String,
    val validCitationIndices: List<Int>
)

object ThinkingCitationParser {
    private val CLOSED_THINK_RE = Regex("<think>(.*?)</think>", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE))
    private val OPEN_THINK_RE = Regex("<think>(.*)$", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE))
    private val CITATION_RE = Regex("\\[(?:Nguồn|Source)\\s*#\\s*(\\d+)(?:\\s*\\|[^\\]]*)?\\]")

    fun parse(rawOutput: String, numChunks: Int): ParsedAssistantResponse {
        val normalized = Normalizer.normalize(rawOutput, Normalizer.Form.NFC)
        val thinkParts = mutableListOf<String>()
        var visible = CLOSED_THINK_RE.replace(normalized) { match ->
            val inner = match.groupValues[1].trim()
            if (inner.isNotEmpty()) thinkParts.add(inner)
            ""
        }
        visible = OPEN_THINK_RE.replace(visible) { match ->
            val inner = match.groupValues[1].trim()
            if (inner.isNotEmpty()) thinkParts.add(inner)
            ""
        }.trim()

        val validIndices = if (numChunks <= 0) {
            emptyList()
        } else {
            CITATION_RE.findAll(visible)
                .mapNotNull { it.groupValues[1].toIntOrNull() }
                .filter { it in 1..numChunks }
                .distinct()
                .sorted()
                .toList()
        }
        return ParsedAssistantResponse(
            thinkingText = thinkParts.takeIf { it.isNotEmpty() }?.joinToString("\n\n"),
            visibleText = visible,
            validCitationIndices = validIndices
        )
    }
}
