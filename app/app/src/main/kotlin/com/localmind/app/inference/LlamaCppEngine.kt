package com.localmind.app.inference

import com.localmind.app.core.ProcessMemoryReader
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.launch

/** Thread-safe JNI-backed llama.cpp (b13801) ARM64 native engine (guards against UAF & races). */
class LlamaCppEngine : LlmEngine {
    companion object {
        init {
            System.loadLibrary("localmind_jni")
        }
    }

    private val lifecycleLock = ReentrantReadWriteLock()
    private val contextLock = Any()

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
        fun onTokenBytes(utf8Bytes: ByteArray)
    }

    private external fun nativeLoadModel(modelPathUtf8: ByteArray, nCtx: Int, nThreads: Int): Long
    private external fun nativeGenerateStream(
        handle: Long,
        promptUtf8: ByteArray,
        maxTokens: Int,
        temperature: Float,
        callback: TokenCallback
    ): DoubleArray
    private external fun nativeCancelGeneration(handle: Long)
    private external fun nativeClearContext(handle: Long)
    private external fun nativeUnloadModel(handle: Long)

    override fun loadModel(modelPath: String, nCtx: Int, nThreads: Int): Boolean {
        // Request cancellation BEFORE acquiring write lock so active generation exits immediately
        cancelGeneration()
        lifecycleLock.write {
            if (nativeHandle != 0L) {
                nativeUnloadModel(nativeHandle)
                nativeHandle = 0L
            }
            val handle = nativeLoadModel(modelPath.toByteArray(Charsets.UTF_8), nCtx, nThreads)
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
    }

    override fun generateStream(
        prompt: String,
        maxTokens: Int,
        temperature: Float
    ): Flow<GenerationEvent> = callbackFlow {
        val job = launch(Dispatchers.IO) {
            lifecycleLock.read {
                val handle = nativeHandle
                if (handle == 0L) {
                    trySend(GenerationEvent.Error("Model chưa được nạp."))
                    close()
                    return@launch
                }
                synchronized(contextLock) {
                    try {
                        val stats = nativeGenerateStream(
                            handle = handle,
                            promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
                            maxTokens = maxTokens,
                            temperature = temperature,
                            callback = object : TokenCallback {
                                override fun onTokenBytes(utf8Bytes: ByteArray) {
                                    trySend(GenerationEvent.Token(String(utf8Bytes, Charsets.UTF_8)))
                                }
                            }
                        )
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
            }
        }
        awaitClose {
            cancelGeneration()
            job.cancel()
        }
    }.buffer(Channel.UNLIMITED)

    override fun cancelGeneration() {
        val handle = nativeHandle
        if (handle != 0L) {
            nativeCancelGeneration(handle)
        }
    }

    override fun clearContext() {
        lifecycleLock.read {
            val handle = nativeHandle
            if (handle != 0L) {
                synchronized(contextLock) {
                    nativeClearContext(handle)
                }
            }
        }
    }

    override fun runBenchmark(nPrompt: Int, nGen: Int): BenchmarkReport? {
        lifecycleLock.read {
            val handle = nativeHandle
            if (handle == 0L) return null
            synchronized(contextLock) {
                val repeats = maxOf(1, nPrompt / 16)
                val prompt = "<|im_start|>user\n" +
                    "Tóm tắt hiệu năng AI cục bộ trên điện thoại Android. ".repeat(repeats) +
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                val stats = nativeGenerateStream(
                    handle = handle,
                    promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
                    maxTokens = nGen,
                    temperature = 0.0f,
                    callback = object : TokenCallback {
                        override fun onTokenBytes(utf8Bytes: ByteArray) = Unit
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
        }
    }

    override fun unloadModel() {
        cancelGeneration()
        lifecycleLock.write {
            val handle = nativeHandle
            if (handle != 0L) {
                nativeUnloadModel(handle)
                nativeHandle = 0L
            }
            activeModelPath = null
        }
    }
}
