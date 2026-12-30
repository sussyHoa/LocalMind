package com.localmind.app.data.download

import com.localmind.app.core.Sha256Verifier
import com.localmind.app.data.ModelCatalogItem
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request

/** Self-contained, foreground-service-free OkHttp coroutine downloader with Range resume & SHA-256 verification. */
class ModelDownloadManager(
    private val client: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .followRedirects(true)
        .followSslRedirects(true)
        .build()
) {
    private val activeJobs = ConcurrentHashMap<String, Job>()
    private val activeCalls = ConcurrentHashMap<String, Call>()

    fun isDownloading(modelId: String): Boolean = activeJobs[modelId]?.isActive == true

    fun startDownload(
        scope: CoroutineScope,
        item: ModelCatalogItem,
        modelsDir: File,
        onProgress: (progressPct: Int, downloadedBytes: Long, totalBytes: Long, speedMbps: Double) -> Unit,
        onVerifying: () -> Unit = {},
        onSuccess: (File) -> Unit,
        onError: (String) -> Unit
    ) {
        if (isDownloading(item.modelId)) return

        val job = scope.launch(Dispatchers.IO) {
            val modelId = item.modelId
            try {
                if (item.sha256.isBlank() || item.hasPlaceholderSha) {
                    onError("Thiếu mã SHA-256 chính thức trong manifest.")
                    return@launch
                }
                if (!item.downloadUrl.startsWith("https://")) {
                    onError("URL tải model không hợp lệ.")
                    return@launch
                }

                modelsDir.mkdirs()
                val destFile = File(modelsDir, "$modelId.gguf")
                val partFile = File(modelsDir, "$modelId.gguf.part")
                val existingBytes = if (partFile.exists()) partFile.length() else 0L

                val remainingNeeded = maxOf(0L, item.sizeBytes - existingBytes) + SPACE_HEADROOM_BYTES
                if (modelsDir.usableSpace in 1L until remainingNeeded) {
                    val needMb = remainingNeeded / (1024L * 1024L)
                    val freeMb = modelsDir.usableSpace / (1024L * 1024L)
                    onError("Không đủ bộ nhớ trống (cần ~${needMb} MB, còn ${freeMb} MB).")
                    return@launch
                }

                val reqBuilder = Request.Builder().url(item.downloadUrl)
                RangeResumeHelper.buildRangeHeader(existingBytes)?.let { reqBuilder.header("Range", it) }

                val call = client.newCall(reqBuilder.build())
                activeCalls[modelId] = call

                call.execute().use { resp ->
                    if (resp.code == 416 && existingBytes > 0L) {
                        onVerifying()
                        finalizeOrFail(partFile, destFile, item.sha256, onSuccess, onError)
                        return@launch
                    }
                    if (!resp.isSuccessful && resp.code != 206) {
                        onError("Lỗi máy chủ HTTP ${resp.code}.")
                        return@launch
                    }

                    val append = RangeResumeHelper.resolveAppendMode(resp.code, existingBytes)
                    var downloaded = if (append) existingBytes else 0L
                    val body = resp.body ?: run {
                        onError("Phản hồi rỗng từ máy chủ.")
                        return@launch
                    }
                    val total = if (item.sizeBytes > 0L) item.sizeBytes else (body.contentLength() + downloaded)

                    val buffer = ByteArray(64 * 1024)
                    var lastReportMs = 0L
                    val startMs = System.currentTimeMillis()
                    FileOutputStream(partFile, append).use { out ->
                        body.byteStream().use { input ->
                            while (true) {
                                ensureActive()
                                val n = input.read(buffer)
                                if (n <= 0) break
                                out.write(buffer, 0, n)
                                downloaded += n
                                val now = System.currentTimeMillis()
                                if (now - lastReportMs >= 250L) {
                                    lastReportMs = now
                                    val pct = if (total > 0L) {
                                        ((downloaded * 100L) / total).toInt().coerceIn(0, 100)
                                    } else 0
                                    val elapsedS = maxOf(0.1, (now - startMs) / 1000.0)
                                    val mbPerSec = (downloaded - existingBytes) / (1024.0 * 1024.0) / elapsedS
                                    onProgress(pct, downloaded, total, mbPerSec)
                                }
                            }
                        }
                    }
                }

                ensureActive()
                onProgress(100, partFile.length(), maxOf(item.sizeBytes, partFile.length()), 0.0)
                onVerifying()
                finalizeOrFail(partFile, destFile, item.sha256, onSuccess, onError)
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                onError(t.message ?: t.javaClass.simpleName)
            } finally {
                activeCalls.remove(modelId)
                activeJobs.remove(modelId)
            }
        }
        activeJobs[item.modelId] = job
    }

    fun cancelDownload(modelId: String, modelsDir: File) {
        activeCalls.remove(modelId)?.cancel()
        activeJobs.remove(modelId)?.cancel()
        File(modelsDir, "$modelId.gguf.part").delete()
    }

    private fun finalizeOrFail(
        partFile: File,
        destFile: File,
        expectedSha: String,
        onSuccess: (File) -> Unit,
        onError: (String) -> Unit
    ) {
        if (!Sha256Verifier.verifyOrQuarantine(partFile, expectedSha)) {
            onError("Kiểm tra SHA-256 thất bại — file lỗi đã bị xóa.")
            return
        }
        if (!LocalGgufImporter.hasGgufMagic(partFile)) {
            partFile.delete()
            onError("File tải về không đúng định dạng GGUF hợp lệ.")
            return
        }
        if (destFile.exists()) destFile.delete()
        if (!partFile.renameTo(destFile)) {
            onError("Không thể lưu file model vào bộ nhớ ứng dụng.")
            return
        }
        onSuccess(destFile)
    }

    companion object {
        private const val SPACE_HEADROOM_BYTES = 128L * 1024L * 1024L
    }
}
