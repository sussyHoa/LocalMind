package com.localmind.app.data.download

import android.content.Context
import androidx.work.CoroutineWorker
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import com.localmind.app.core.Sha256Verifier
import java.io.File
import java.io.FileOutputStream
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request

class ModelDownloadWorker(
    context: Context,
    params: WorkerParameters
) : CoroutineWorker(context, params) {

    private val client = OkHttpClient.Builder().followRedirects(true).build()

    override suspend fun doWork(): Result = withContext(Dispatchers.IO) {
        val url = inputData.getString(KEY_URL) ?: return@withContext Result.failure()
        val destPath = inputData.getString(KEY_DEST_PATH) ?: return@withContext Result.failure()
        val expectedSha = inputData.getString(KEY_EXPECTED_SHA256) ?: ""
        val totalExpected = inputData.getLong(KEY_TOTAL_BYTES, -1L)

        val destFile = File(destPath)
        destFile.parentFile?.mkdirs()
        val partFile = File("$destPath.part")
        val existingBytes = if (partFile.exists()) partFile.length() else 0L

        val reqBuilder = Request.Builder().url(url)
        RangeResumeHelper.buildRangeHeader(existingBytes)?.let { reqBuilder.header("Range", it) }

        try {
            client.newCall(reqBuilder.build()).execute().use { resp ->
                if (resp.code == 416 && existingBytes > 0L) {
                    // Partial file already reached server length — verify hash directly
                    if (expectedSha.isBlank() || expectedSha.startsWith("0".repeat(32))) {
                        return@withContext Result.failure(workDataOf(KEY_ERROR to "Thiếu mã SHA-256 hợp lệ để xác thực model."))
                    }
                    if (!Sha256Verifier.verifyOrQuarantine(partFile, expectedSha)) {
                        return@withContext Result.failure(workDataOf(KEY_ERROR to "Kiểm tra SHA-256 thất bại — file lỗi đã bị xóa."))
                    }
                    if (destFile.exists()) destFile.delete()
                    return@withContext if (partFile.renameTo(destFile)) {
                        Result.success(workDataOf(KEY_DEST_PATH to destFile.absolutePath))
                    } else {
                        Result.failure(workDataOf(KEY_ERROR to "Không thể lưu file model."))
                    }
                }
                if (!resp.isSuccessful && resp.code != 206) {
                    return@withContext Result.failure(workDataOf(KEY_ERROR to "HTTP ${resp.code}"))
                }
                val append = RangeResumeHelper.resolveAppendMode(resp.code, existingBytes)
                var downloaded = if (append) existingBytes else 0L
                val body = resp.body ?: return@withContext Result.failure()
                val total = if (totalExpected > 0) totalExpected else (body.contentLength() + downloaded)

                val buffer = ByteArray(64 * 1024)
                var lastReportMs = 0L
                val startMs = System.currentTimeMillis()
                FileOutputStream(partFile, append).use { out ->
                    body.byteStream().use { input ->
                        while (true) {
                            if (isStopped) return@withContext Result.retry()
                            val n = input.read(buffer)
                            if (n <= 0) break
                            out.write(buffer, 0, n)
                            downloaded += n
                            val now = System.currentTimeMillis()
                            if (now - lastReportMs >= 250L) {
                                lastReportMs = now
                                val pct = if (total > 0) ((downloaded * 100) / total).toInt().coerceIn(0, 100) else 0
                                val elapsedS = maxOf(0.1, (now - startMs) / 1000.0)
                                val mbPerSec = (downloaded - existingBytes) / (1024.0 * 1024.0) / elapsedS
                                setProgress(
                                    workDataOf(
                                        KEY_PROGRESS_PCT to pct,
                                        KEY_DOWNLOADED_BYTES to downloaded,
                                        KEY_SPEED_MBPS to mbPerSec
                                    )
                                )
                            }
                        }
                    }
                }
            }

            // Fail-closed SHA-256 verification: reject blank or placeholder hashes
            if (expectedSha.isBlank() || expectedSha.startsWith("0".repeat(32))) {
                partFile.delete()
                return@withContext Result.failure(
                    workDataOf(KEY_ERROR to "Thiếu mã SHA-256 chính thức trong manifest — hãy import thủ công qua USB.")
                )
            }
            val ok = Sha256Verifier.verifyOrQuarantine(partFile, expectedSha)
            if (!ok) {
                return@withContext Result.failure(
                    workDataOf(KEY_ERROR to "Kiểm tra SHA-256 thất bại — file lỗi đã bị xóa.")
                )
            }
            if (destFile.exists()) destFile.delete()
            if (!partFile.renameTo(destFile)) {
                return@withContext Result.failure(workDataOf(KEY_ERROR to "Không thể lưu file model."))
            }
            Result.success(workDataOf(KEY_DEST_PATH to destFile.absolutePath))
        } catch (e: Exception) {
            Result.failure(workDataOf(KEY_ERROR to (e.message ?: "Lỗi tải model")))
        }
    }

    companion object {
        const val KEY_URL = "url"
        const val KEY_DEST_PATH = "dest_path"
        const val KEY_EXPECTED_SHA256 = "expected_sha256"
        const val KEY_TOTAL_BYTES = "total_bytes"
        const val KEY_PROGRESS_PCT = "progress_pct"
        const val KEY_DOWNLOADED_BYTES = "downloaded_bytes"
        const val KEY_SPEED_MBPS = "speed_mbps"
        const val KEY_ERROR = "error"
    }
}
