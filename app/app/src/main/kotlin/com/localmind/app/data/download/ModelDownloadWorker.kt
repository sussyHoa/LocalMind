package com.localmind.app.data.download

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.content.pm.ServiceInfo
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.work.CoroutineWorker
import androidx.work.ForegroundInfo
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import com.localmind.app.core.Sha256Verifier
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request

class ModelDownloadWorker(
    context: Context,
    params: WorkerParameters
) : CoroutineWorker(context, params) {

    private val client = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .followRedirects(true)
        .followSslRedirects(true)
        .build()

    override suspend fun doWork(): Result = withContext(Dispatchers.IO) {
        val url = inputData.getString(KEY_URL) ?: return@withContext Result.failure()
        val destPath = inputData.getString(KEY_DEST_PATH) ?: return@withContext Result.failure()
        val expectedSha = inputData.getString(KEY_EXPECTED_SHA256) ?: ""
        val totalExpected = inputData.getLong(KEY_TOTAL_BYTES, -1L)
        val modelId = inputData.getString(KEY_MODEL_ID) ?: File(destPath).nameWithoutExtension
        val displayName = inputData.getString(KEY_DISPLAY_NAME) ?: modelId

        val destFile = File(destPath)
        destFile.parentFile?.mkdirs()
        val partFile = File("$destPath.part")
        val existingBytes = if (partFile.exists()) partFile.length() else 0L

        trySetForeground(displayName, 0, modelId.hashCode())

        val reqBuilder = Request.Builder().url(url)
        RangeResumeHelper.buildRangeHeader(existingBytes)?.let { reqBuilder.header("Range", it) }

        try {
            client.newCall(reqBuilder.build()).execute().use { resp ->
                if (resp.code == 416 && existingBytes > 0L) {
                    // Partial file already reached server length — verify hash & GGUF magic directly
                    return@withContext finalizeDownloadedFile(partFile, destFile, expectedSha, modelId)
                }
                if (!resp.isSuccessful && resp.code != 206) {
                    return@withContext Result.failure(workDataOf(KEY_ERROR to "HTTP ${resp.code}", KEY_MODEL_ID to modelId))
                }
                val append = RangeResumeHelper.resolveAppendMode(resp.code, existingBytes)
                var downloaded = if (append) existingBytes else 0L
                val body = resp.body ?: return@withContext Result.failure(
                    workDataOf(KEY_ERROR to "Phản hồi rỗng từ máy chủ.", KEY_MODEL_ID to modelId)
                )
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
                                        KEY_MODEL_ID to modelId,
                                        KEY_PROGRESS_PCT to pct,
                                        KEY_DOWNLOADED_BYTES to downloaded,
                                        KEY_SPEED_MBPS to mbPerSec
                                    )
                                )
                                trySetForeground(displayName, pct, modelId.hashCode())
                            }
                        }
                    }
                }
            }

            finalizeDownloadedFile(partFile, destFile, expectedSha, modelId)
        } catch (e: Exception) {
            Result.failure(workDataOf(KEY_ERROR to (e.message ?: "Lỗi tải model"), KEY_MODEL_ID to modelId))
        }
    }

    private fun finalizeDownloadedFile(
        partFile: File,
        destFile: File,
        expectedSha: String,
        modelId: String
    ): Result {
        // Fail-closed SHA-256 verification: reject blank or placeholder hashes
        if (expectedSha.isBlank() || expectedSha.startsWith("0".repeat(32))) {
            partFile.delete()
            return Result.failure(
                workDataOf(
                    KEY_ERROR to "Thiếu mã SHA-256 chính thức trong manifest.",
                    KEY_MODEL_ID to modelId
                )
            )
        }
        val ok = Sha256Verifier.verifyOrQuarantine(partFile, expectedSha)
        if (!ok) {
            return Result.failure(
                workDataOf(
                    KEY_ERROR to "Kiểm tra SHA-256 thất bại — file lỗi đã bị xóa.",
                    KEY_MODEL_ID to modelId
                )
            )
        }
        if (destFile.extension.equals("gguf", ignoreCase = true) && !LocalGgufImporter.hasGgufMagic(partFile)) {
            partFile.delete()
            return Result.failure(
                workDataOf(
                    KEY_ERROR to "File tải về không đúng định dạng GGUF hợp lệ.",
                    KEY_MODEL_ID to modelId
                )
            )
        }
        if (destFile.exists()) destFile.delete()
        if (!partFile.renameTo(destFile)) {
            return Result.failure(
                workDataOf(KEY_ERROR to "Không thể lưu file model.", KEY_MODEL_ID to modelId)
            )
        }
        return Result.success(
            workDataOf(
                KEY_DEST_PATH to destFile.absolutePath,
                KEY_MODEL_ID to modelId
            )
        )
    }

    private suspend fun trySetForeground(displayName: String, progressPct: Int, notifId: Int) {
        try {
            setForeground(createForegroundInfo(displayName, progressPct, notifId))
        } catch (ce: CancellationException) {
            throw ce
        } catch (_: Exception) {
            // Android 14+/15+/16 may deny foreground promotion when notifications are restricted
        }
    }

    private fun createForegroundInfo(displayName: String, progressPct: Int, notifId: Int): ForegroundInfo {
        val nm = applicationContext.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Tải xuống Model AI",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "Hiển thị tiến trình tải gói model AI về máy"
            }
            nm.createNotificationChannel(channel)
        }
        val notification = NotificationCompat.Builder(applicationContext, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle("Đang tải $displayName")
            .setContentText("Tiến trình: $progressPct%")
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(100, progressPct.coerceIn(0, 100), progressPct <= 0)
            .build()

        val id = (notifId and 0x7FFFFFFF).coerceAtLeast(1001)
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ForegroundInfo(id, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            ForegroundInfo(id, notification)
        }
    }

    companion object {
        const val CHANNEL_ID = "localmind_downloads"
        const val KEY_URL = "url"
        const val KEY_DEST_PATH = "dest_path"
        const val KEY_EXPECTED_SHA256 = "expected_sha256"
        const val KEY_TOTAL_BYTES = "total_bytes"
        const val KEY_MODEL_ID = "model_id"
        const val KEY_DISPLAY_NAME = "display_name"
        const val KEY_PROGRESS_PCT = "progress_pct"
        const val KEY_DOWNLOADED_BYTES = "downloaded_bytes"
        const val KEY_SPEED_MBPS = "speed_mbps"
        const val KEY_ERROR = "error"
    }
}
