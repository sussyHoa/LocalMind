package com.localmind.app.core

import java.io.File
import java.io.FileInputStream
import java.security.MessageDigest

object Sha256Verifier {
    private const val BUFFER_BYTES = 1024 * 1024 // 1 MB streaming buffer

    fun computeFileSha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(BUFFER_BYTES)
        FileInputStream(file).use { input ->
            while (true) {
                val read = input.read(buffer)
                if (read <= 0) break
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    fun verifyOrQuarantine(partFile: File, expectedSha256: String): Boolean {
        if (!partFile.exists()) return false
        val actual = computeFileSha256(partFile)
        if (actual.equals(expectedSha256.trim(), ignoreCase = true)) {
            return true
        }
        partFile.delete()
        return false
    }
}
