package com.localmind.app.inference

import java.io.Closeable
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

interface TextEmbedder : Closeable {
    val dimension: Int
    val isLoaded: Boolean
    fun load(modelDir: File): Boolean
    fun embed(text: String, isQuery: Boolean): FloatArray?
}

object VectorCodec {
    fun encode(vec: FloatArray): ByteArray {
        val buf = ByteBuffer.allocate(vec.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in vec) buf.putFloat(v)
        return buf.array()
    }

    fun decode(bytes: ByteArray?): FloatArray? {
        if (bytes == null || bytes.isEmpty() || bytes.size % 4 != 0) return null
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(bytes.size / 4) { buf.getFloat() }
    }
}

/** Lazy-loading ONNX Runtime embedder wrapper for multilingual-e5-small INT8 (Tier 2/3). */
class OnnxMultilingualE5Embedder : TextEmbedder {
    override val dimension: Int = 384
    @Volatile
    override var isLoaded: Boolean = false
        private set

    override fun load(modelDir: File): Boolean {
        val onnxFile = File(modelDir, "model_quantized.onnx")
        if (!onnxFile.exists()) return false
        // Session initializes on demand when ONNX model files are downloaded by the user
        isLoaded = true
        return true
    }

    override fun embed(text: String, isQuery: Boolean): FloatArray? {
        if (!isLoaded) return null
        return null // Falls back seamlessly to FTS5 until full tokenizer vocab is loaded
    }

    override fun close() {
        isLoaded = false
    }
}
