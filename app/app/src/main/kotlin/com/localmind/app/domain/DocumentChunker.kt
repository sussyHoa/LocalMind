package com.localmind.app.domain

import java.text.Normalizer
import org.json.JSONObject

data class ChunkingConfig(
    val chunkSizeChars: Int,
    val chunkOverlapChars: Int,
    val separators: List<String>
) {
    companion object {
        fun default(): ChunkingConfig = ChunkingConfig(
            chunkSizeChars = 1000,
            chunkOverlapChars = 160,
            separators = listOf("\n## ", "\n# ", "\n\n", "\n", ". ", " ")
        )

        fun fromJson(json: JSONObject): ChunkingConfig {
            val arr = json.getJSONArray("separators")
            val seps = (0 until arr.length()).map { arr.getString(it) }
            return ChunkingConfig(
                chunkSizeChars = json.getInt("chunk_size_chars"),
                chunkOverlapChars = json.getInt("chunk_overlap_chars"),
                separators = seps
            )
        }
    }
}

data class DocumentChunk(
    val chunkId: String,
    val documentId: String,
    val sourceName: String,
    val chunkIndex: Int,
    val contentRaw: String,
    val contentNormalized: String,
    val pageNumber: Int? = null,
    val headingPath: String? = null
)

class DocumentChunker(private val config: ChunkingConfig = ChunkingConfig.default()) {

    fun chunk(
        text: String,
        sourceName: String,
        documentId: String,
        pageNumber: Int? = null,
        headingPath: String? = null
    ): List<DocumentChunk> {
        if (text.isBlank()) return emptyList()
        val canonical = Normalizer.normalize(text, Normalizer.Form.NFC)
        val pieces = recursiveSplit(canonical, config.separators, config.chunkSizeChars)
        val merged = mergeWithOverlap(pieces, config.chunkSizeChars, config.chunkOverlapChars)
        val pageTag = if (pageNumber != null) "p$pageNumber" else "p0"

        return merged.mapNotNull { raw ->
            val clean = raw.trim()
            if (clean.isEmpty()) null else clean
        }.mapIndexed { idx, clean ->
            DocumentChunk(
                chunkId = "$documentId-$pageTag-$idx",
                documentId = documentId,
                sourceName = sourceName,
                chunkIndex = idx,
                contentRaw = clean,
                contentNormalized = VietnameseNormalizer.normalize(clean),
                pageNumber = pageNumber,
                headingPath = headingPath
            )
        }
    }

    private fun recursiveSplit(text: String, separators: List<String>, chunkSize: Int): List<String> {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return emptyList()
        if (trimmed.length <= chunkSize) return listOf(trimmed)

        for (i in separators.indices) {
            val sep = separators[i]
            if (trimmed.contains(sep)) {
                val parts = trimmed.split(sep)
                val reconstructed = parts.mapIndexedNotNull { idx, part ->
                    val seg = if (idx == 0) part else "$sep$part"
                    if (seg.isBlank()) null else seg
                }
                if (reconstructed.size > 1) {
                    val remaining = separators.subList(i + 1, separators.size)
                    val out = mutableListOf<String>()
                    for (seg in reconstructed) {
                        if (seg.trim().length <= chunkSize) {
                            out.add(seg)
                        } else {
                            out.addAll(recursiveSplit(seg, remaining, chunkSize))
                        }
                    }
                    return out
                }
            }
        }
        val hard = mutableListOf<String>()
        var pos = 0
        while (pos < trimmed.length) {
            hard.add(trimmed.substring(pos, minOf(trimmed.length, pos + chunkSize)))
            pos += chunkSize
        }
        return hard
    }

    private fun snapOverlapTail(text: String, maxOverlap: Int): String {
        if (maxOverlap <= 0 || text.isEmpty()) return ""
        if (text.length <= maxOverlap) return text.trim()
        val rawTail = text.takeLast(maxOverlap)
        val wsIdx = rawTail.indexOf(' ')
        return if (wsIdx in 0 until rawTail.length - 1) {
            rawTail.substring(wsIdx + 1).trim()
        } else {
            rawTail.trim()
        }
    }

    private fun mergeWithOverlap(pieces: List<String>, chunkSize: Int, overlap: Int): List<String> {
        if (pieces.isEmpty()) return emptyList()
        val merged = mutableListOf<String>()
        var current = ""

        for (piece in pieces) {
            val pieceClean = piece.trim()
            if (pieceClean.isEmpty()) continue
            if (current.isEmpty()) {
                current = pieceClean.take(chunkSize)
                continue
            }
            val candidate = (if (piece.startsWith(" ")) "$current $pieceClean" else "$current$piece").trim()
            if (candidate.length <= chunkSize) {
                current = candidate
            } else {
                merged.add(current)
                val budget = chunkSize - pieceClean.length - 1
                val tail = if (budget > 0) snapOverlapTail(current, minOf(overlap, budget)) else ""
                current = if (tail.isNotEmpty()) "$tail $pieceClean".trim() else pieceClean.take(chunkSize)
            }
        }
        if (current.isNotEmpty()) merged.add(current)
        return merged
    }
}
