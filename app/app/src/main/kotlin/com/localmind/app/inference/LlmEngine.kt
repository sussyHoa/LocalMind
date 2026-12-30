package com.localmind.app.inference

import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import java.util.concurrent.atomic.AtomicBoolean

data class GenerationMetrics(
    val ttftMs: Long,
    val promptEvalTps: Double,
    val generationTps: Double,
    val generatedTokens: Int
)

data class BenchmarkReport(
    val modelPath: String,
    val nCtx: Int,
    val nThreads: Int,
    val ttftMs: Long,
    val promptEvalTps: Double,
    val generationTps: Double,
    val peakRssMb: Double
)

sealed class GenerationEvent {
    data class Token(val text: String) : GenerationEvent()
    data class Done(val metrics: GenerationMetrics) : GenerationEvent()
    data class Cancelled(val metrics: GenerationMetrics) : GenerationEvent()
    data class Error(val message: String) : GenerationEvent()
}

interface LlmEngine {
    val isLoaded: Boolean
    val activeModelPath: String?
    fun loadModel(modelPath: String, nCtx: Int, nThreads: Int): Boolean
    fun generateStream(prompt: String, maxTokens: Int = 512, temperature: Float = 0.2f): Flow<GenerationEvent>
    fun cancelGeneration()
    fun clearContext()
    fun runBenchmark(nPrompt: Int = 128, nGen: Int = 64): BenchmarkReport?
    fun unloadModel()
}

class FakeLlmEngine(
    private val tokens: List<String> = listOf("Xin ", "chào ", "từ ", "LocalMind ", "offline."),
    private val tokenDelayMs: Long = 0L
) : LlmEngine {
    @Volatile
    override var isLoaded: Boolean = false
        private set
    @Volatile
    override var activeModelPath: String? = null
        private set
    @Volatile
    var lastPrompt: String = ""
        private set
    private val cancelRequested = AtomicBoolean(false)

    override fun loadModel(modelPath: String, nCtx: Int, nThreads: Int): Boolean {
        isLoaded = true
        activeModelPath = modelPath
        return true
    }

    override fun generateStream(
        prompt: String,
        maxTokens: Int,
        temperature: Float
    ): Flow<GenerationEvent> = flow {
        lastPrompt = prompt
        if (!isLoaded) {
            emit(GenerationEvent.Error("Model chưa được nạp."))
            return@flow
        }
        cancelRequested.set(false)
        var count = 0
        val limit = minOf(maxTokens, tokens.size)
        for (i in 0 until limit) {
            if (cancelRequested.get()) {
                emit(
                    GenerationEvent.Cancelled(
                        GenerationMetrics(ttftMs = 42L, promptEvalTps = 120.0, generationTps = 28.5, generatedTokens = count)
                    )
                )
                return@flow
            }
            if (tokenDelayMs > 0) delay(tokenDelayMs)
            count++
            emit(GenerationEvent.Token(tokens[i]))
        }
        emit(
            GenerationEvent.Done(
                GenerationMetrics(ttftMs = 42L, promptEvalTps = 120.0, generationTps = 28.5, generatedTokens = count)
            )
        )
    }

    override fun cancelGeneration() {
        cancelRequested.set(true)
    }

    override fun clearContext() = Unit

    override fun runBenchmark(nPrompt: Int, nGen: Int): BenchmarkReport? {
        if (!isLoaded) return null
        return BenchmarkReport(
            modelPath = activeModelPath ?: "",
            nCtx = 4096,
            nThreads = 6,
            ttftMs = 110L,
            promptEvalTps = 185.0,
            generationTps = 31.4,
            peakRssMb = 1480.0
        )
    }

    override fun unloadModel() {
        cancelRequested.set(true)
        isLoaded = false
        activeModelPath = null
    }
}
