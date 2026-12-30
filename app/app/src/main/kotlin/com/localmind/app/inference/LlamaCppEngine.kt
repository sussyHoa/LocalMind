package com.localmind.app.inference

import com.localmind.app.core.ProcessMemoryReader
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.launch

/** JNI-backed llama.cpp (b13801) ARM64 native engine. */
class LlamaCppEngine : LlmEngine {
    companion object {
        init {
            System.loadLibrary("localmind_jni")
        }
    }

    @Volatile
    private var nativeHandle: Long = 0L

    @Volatile
    private var lastNCtx: Int = 2048

    @Volatile
    private var lastNThreads: Int = 4

    override val isLoaded: Boolean
        get() = nativeHandle != 0L

    @Volatile
    override var activeModelPath: String? = null
        private set

    interface TokenCallback {
        fun onToken(piece: String)
    }

    private external fun nativeLoadModel(modelPath: String, nCtx: Int, nThreads: Int): Long
    private external fun nativeGenerateStream(
        handle: Long,
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        callback: TokenCallback
    ): DoubleArray
    private external fun nativeCancelGeneration(handle: Long)
    private external fun nativeClearContext(handle: Long)
    private external fun nativeUnloadModel(handle: Long)

    @Synchronized
    override fun loadModel(modelPath: String, nCtx: Int, nThreads: Int): Boolean {
        if (nativeHandle != 0L) {
            nativeUnloadModel(nativeHandle)
            nativeHandle = 0L
        }
        val handle = nativeLoadModel(modelPath, nCtx, nThreads)
        nativeHandle = handle
        if (handle != 0L) {
            activeModelPath = modelPath
            lastNCtx = nCtx
            lastNThreads = nThreads
            return true
        }
        activeModelPath = null
        return false
    }

    override fun generateStream(
        prompt: String,
        maxTokens: Int,
        temperature: Float
    ): Flow<GenerationEvent> = callbackFlow {
        val handle = nativeHandle
        if (handle == 0L) {
            trySend(GenerationEvent.Error("Model chưa được nạp."))
            close()
            return@callbackFlow
        }
        val job = launch(Dispatchers.IO) {
            try {
                val stats = nativeGenerateStream(
                    handle = handle,
                    prompt = prompt,
                    maxTokens = maxTokens,
                    temperature = temperature,
                    callback = object : TokenCallback {
                        override fun onToken(piece: String) {
                            trySend(GenerationEvent.Token(piece))
                        }
                    }
                )
                // stats: [status(0=done,1=cancelled,2=error), ttftMs, promptEvalTps, genTps, genTokens]
                val status = stats.getOrElse(0) { 2.0 }.toInt()
                val metrics = GenerationMetrics(
                    ttftMs = stats.getOrElse(1) { 0.0 }.toLong(),
                    promptEvalTps = stats.getOrElse(2) { 0.0 },
                    generationTps = stats.getOrElse(3) { 0.0 },
                    generatedTokens = stats.getOrElse(4) { 0.0 }.toInt()
                )
                when (status) {
                    0 -> trySend(GenerationEvent.Done(metrics))
                    1 -> trySend(GenerationEvent.Cancelled(metrics))
                    else -> trySend(GenerationEvent.Error("Lỗi khi sinh văn bản (code=$status)."))
                }
            } catch (e: Exception) {
                trySend(GenerationEvent.Error(e.message ?: "Native inference error"))
            } finally {
                close()
            }
        }
        awaitClose {
            nativeCancelGeneration(handle)
            job.cancel()
        }
    }

    override fun cancelGeneration() {
        val handle = nativeHandle
        if (handle != 0L) {
            nativeCancelGeneration(handle)
        }
    }

    override fun clearContext() {
        val handle = nativeHandle
        if (handle != 0L) {
            nativeClearContext(handle)
        }
    }

    override fun runBenchmark(nPrompt: Int, nGen: Int): BenchmarkReport? {
        val handle = nativeHandle
        if (handle == 0L) return null
        val prompt = "<|im_start|>user\n" + "Hãy tóm tắt ngắn gọn thông tin công nghệ di động offline. ".repeat(6) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        val stats = nativeGenerateStream(
            handle = handle,
            prompt = prompt,
            maxTokens = nGen,
            temperature = 0.0f,
            callback = object : TokenCallback {
                override fun onToken(piece: String) = Unit
            }
        )
        return BenchmarkReport(
            modelPath = activeModelPath ?: "",
            nCtx = lastNCtx,
            nThreads = lastNThreads,
            ttftMs = stats.getOrElse(1) { 0.0 }.toLong(),
            promptEvalTps = stats.getOrElse(2) { 0.0 },
            generationTps = stats.getOrElse(3) { 0.0 },
            peakRssMb = ProcessMemoryReader.readProcessRssMb()
        )
    }

    @Synchronized
    override fun unloadModel() {
        val handle = nativeHandle
        if (handle != 0L) {
            nativeCancelGeneration(handle)
            nativeUnloadModel(handle)
            nativeHandle = 0L
        }
        activeModelPath = null
    }
}
