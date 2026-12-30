package com.localmind.app.core

sealed class MemoryDecision {
    data class Allowed(val nCtx: Int) : MemoryDecision()
    data class SuggestLighterTier(val reason: String, val requiredBytes: Long, val availableBytes: Long) : MemoryDecision()
}

object MemoryGuard {
    private const val MB = 1024L * 1024L
    private const val BASE_OVERHEAD_BYTES = 250L * MB
    private const val WEIGHT_MULTIPLIER = 1.35
    const val BATCH_INDEXING_UNLOAD_THRESHOLD_BYTES = 1536L * MB

    private val CTX_STEPS = listOf(8192, 4096, 2048, 1024)

    fun estimatedKvCacheBytes(nCtx: Int): Long = when {
        nCtx >= 8192 -> 640L * MB
        nCtx >= 4096 -> 320L * MB
        nCtx >= 2048 -> 160L * MB
        else -> 80L * MB
    }

    fun requiredMemoryBytes(fileSizeBytes: Long, nCtx: Int): Long {
        val base = (fileSizeBytes * WEIGHT_MULTIPLIER).toLong() + BASE_OVERHEAD_BYTES
        val extraKv = maxOf(0L, estimatedKvCacheBytes(nCtx) - estimatedKvCacheBytes(2048))
        return base + extraKv
    }

    fun evaluateLoad(
        fileSizeBytes: Long,
        availRamBytes: Long,
        requestedCtx: Int
    ): MemoryDecision {
        val candidates = buildList {
            add(requestedCtx)
            CTX_STEPS.filter { it < requestedCtx }.forEach { add(it) }
        }.distinct().sortedDescending()

        for (ctx in candidates) {
            val need = requiredMemoryBytes(fileSizeBytes, ctx)
            if (availRamBytes >= need) {
                return MemoryDecision.Allowed(ctx)
            }
        }
        val minNeed = requiredMemoryBytes(fileSizeBytes, 1024)
        return MemoryDecision.SuggestLighterTier(
            reason = "RAM trống không đủ (${availRamBytes / MB} MB < cần ${minNeed / MB} MB).",
            requiredBytes = minNeed,
            availableBytes = availRamBytes
        )
    }

    fun shouldUnloadLlmForBatchIndexing(tier: DeviceTier, availRamBytes: Long): Boolean {
        return tier != DeviceTier.FLAGSHIP_12GB_PLUS && availRamBytes < BATCH_INDEXING_UNLOAD_THRESHOLD_BYTES
    }
}
