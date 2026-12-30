package com.localmind.app.domain

import com.localmind.app.core.DeviceTier
import kotlin.math.sqrt

sealed class RagScope {
    data object All : RagScope()
    data object NotesOnly : RagScope()
    data class SelectedDocs(val documentIds: Set<String>) : RagScope()
}

data class IndexedChunk(
    val chunk: DocumentChunk,
    val isNote: Boolean,
    val embedding: FloatArray? = null
)

class HybridRagRetriever(
    private val rrfK: Int = 60,
    private val topK: Int = 4,
    private val candidatePool: Int = 15
) {
    fun matchesScope(item: IndexedChunk, scope: RagScope): Boolean = when (scope) {
        RagScope.All -> true
        RagScope.NotesOnly -> item.isNote
        is RagScope.SelectedDocs -> item.chunk.documentId in scope.documentIds
    }

    fun rankByCosine(queryEmbedding: FloatArray, candidates: List<IndexedChunk>): List<DocumentChunk> {
        return candidates.mapNotNull { item ->
            val vec = item.embedding ?: return@mapNotNull null
            if (vec.size != queryEmbedding.size) return@mapNotNull null
            item.chunk to cosineSimilarity(queryEmbedding, vec)
        }
            .sortedByDescending { it.second }
            .take(candidatePool)
            .map { it.first }
    }

    fun fuseAndSelect(
        ftsRanked: List<DocumentChunk>,
        vectorRanked: List<DocumentChunk>,
        allCandidates: List<IndexedChunk>,
        tier: DeviceTier,
        scope: RagScope,
        maxContextChars: Int
    ): List<DocumentChunk> {
        val allowedIds = allCandidates
            .filter { matchesScope(it, scope) }
            .map { it.chunk.chunkId }
            .toSet()

        val filteredFts = ftsRanked.filter { it.chunkId in allowedIds }.take(candidatePool)
        val ranked: List<DocumentChunk> = if (!tier.enableHybridEmbedding || vectorRanked.isEmpty()) {
            filteredFts
        } else {
            val filteredVec = vectorRanked.filter { it.chunkId in allowedIds }.take(candidatePool)
            val scores = mutableMapOf<String, Double>()
            val byId = mutableMapOf<String, DocumentChunk>()

            filteredFts.forEachIndexed { idx, chunk ->
                byId[chunk.chunkId] = chunk
                scores[chunk.chunkId] = (scores[chunk.chunkId] ?: 0.0) + 1.0 / (rrfK + idx + 1)
            }
            filteredVec.forEachIndexed { idx, chunk ->
                byId[chunk.chunkId] = chunk
                scores[chunk.chunkId] = (scores[chunk.chunkId] ?: 0.0) + 1.0 / (rrfK + idx + 1)
            }
            scores.entries
                .sortedByDescending { it.value }
                .mapNotNull { byId[it.key] }
        }

        val selected = mutableListOf<DocumentChunk>()
        var usedChars = 0
        for (chunk in ranked) {
            if (selected.size >= topK) break
            val nextSize = usedChars + chunk.contentRaw.length
            if (selected.isNotEmpty() && nextSize > maxContextChars) break
            selected.add(chunk)
            usedChars = nextSize
        }
        return selected
    }

    private fun cosineSimilarity(a: FloatArray, b: FloatArray): Double {
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for (i in a.indices) {
            dot += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        val denom = sqrt(normA) * sqrt(normB)
        return if (denom == 0.0) 0.0 else dot / denom
    }
}
