package com.localmind.app.data.download

import com.localmind.app.core.Sha256Verifier
import com.localmind.app.data.ModelCatalogItem
import com.localmind.app.data.ModelCatalogRepository
import java.io.File
import java.io.FileInputStream

object RangeResumeHelper {
    fun buildRangeHeader(existingBytes: Long): String? {
        return if (existingBytes > 0L) "bytes=$existingBytes-" else null
    }

    fun resolveAppendMode(httpStatusCode: Int, existingBytes: Long): Boolean {
        return httpStatusCode == 206 && existingBytes > 0L
    }
}

sealed class ImportResult {
    data class Verified(val file: File, val sha256: String, val catalogItem: ModelCatalogItem) : ImportResult()
    data class UnverifiedCustom(val file: File, val sha256: String) : ImportResult()
    data class Failed(val reason: String) : ImportResult()
}

class LocalGgufImporter(private val catalog: ModelCatalogRepository) {
    fun verifyImportedFile(targetFile: File, expectedSha256: String? = null): ImportResult {
        if (!targetFile.exists() || targetFile.length() == 0L) {
            return ImportResult.Failed("File GGUF trống hoặc không tồn tại.")
        }
        val sha = Sha256Verifier.computeFileSha256(targetFile)
        if (!expectedSha256.isNullOrBlank() && !sha.equals(expectedSha256, ignoreCase = true)) {
            targetFile.delete()
            return ImportResult.Failed("Mã SHA-256 không khớp — đã xóa file lỗi để đảm bảo an toàn.")
        }
        val matched = catalog.findBySha256(sha)
        return if (matched != null) {
            ImportResult.Verified(targetFile, sha, matched)
        } else {
            ImportResult.UnverifiedCustom(targetFile, sha)
        }
    }

    companion object {
        private val GGUF_MAGIC = byteArrayOf('G'.code.toByte(), 'G'.code.toByte(), 'U'.code.toByte(), 'F'.code.toByte())

        fun sanitizeFileName(rawName: String): String {
            val base = File(rawName.replace('\\', '/')).name
            val cleaned = base.replace(Regex("[^A-Za-z0-9._-]"), "_")
            return cleaned.ifBlank { "imported_model.gguf" }
        }

        fun hasGgufMagic(file: File): Boolean {
            if (!file.exists() || file.length() < 4L) return false
            val header = ByteArray(4)
            FileInputStream(file).use { input ->
                val read = input.read(header)
                if (read < 4) return false
            }
            return header.contentEquals(GGUF_MAGIC)
        }
    }
}
