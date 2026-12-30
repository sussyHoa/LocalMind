package com.localmind.app

import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.lifecycleScope
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import androidx.work.workDataOf
import com.localmind.app.data.download.ImportResult
import com.localmind.app.data.download.LocalGgufImporter
import com.localmind.app.data.download.ModelDownloadWorker
import com.localmind.app.data.parser.MarkdownDocumentParser
import com.localmind.app.data.parser.ParseResult
import com.localmind.app.data.parser.PdfDocumentParser
import com.localmind.app.data.parser.TxtDocumentParser
import com.localmind.app.ui.LocalMindApp
import com.localmind.app.ui.knowledge.KnowledgeItemUi
import com.localmind.app.ui.models.ModelDownloadState
import com.localmind.app.ui.theme.LocalMindTheme
import com.tom_roush.pdfbox.io.MemoryUsageSetting
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.text.PDFTextStripper
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.util.UUID
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    private lateinit var app: LocalMindApplication
    private var pendingCustomModel by mutableStateOf<Pair<File, String>?>(null)

    private val importDocumentLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) handleImportDocument(uri)
    }

    private val importGgufLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) handleImportGguf(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        app = application as LocalMindApplication

        observeDownloads()

        setContent {
            LocalMindTheme {
                LocalMindApp(
                    isSupportedDevice = app.modelsViewModel.uiState.value.profile.isSupported,
                    chatViewModel = app.chatViewModel,
                    knowledgeViewModel = app.knowledgeViewModel,
                    modelsViewModel = app.modelsViewModel,
                    onCreateNote = { title, body ->
                        app.appScope.launch(Dispatchers.IO) {
                            app.knowledgeViewModel.saveMarkdownNote(title, body)
                        }
                    },
                    onImportDocument = {
                        importDocumentLauncher.launch(arrayOf("application/pdf", "text/plain", "text/markdown", "*/*"))
                    },
                    onImportGguf = {
                        importGgufLauncher.launch(arrayOf("*/*"))
                    },
                    onDownloadModel = { modelId -> enqueueDownload(modelId) },
                    onCancelDownload = { modelId -> cancelDownload(modelId) },
                    onActivateInstalledModel = { modelId -> activateInstalledModel(modelId) },
                    onDeleteInstalledModel = { modelId -> deleteInstalledModel(modelId) },
                    onRunBenchmark = {
                        app.appScope.launch(Dispatchers.IO) {
                            app.modelsViewModel.runBenchmark()
                        }
                    }
                )

                pendingCustomModel?.let { (file, sha) ->
                    AlertDialog(
                        onDismissRequest = {
                            file.delete()
                            pendingCustomModel = null
                        },
                        title = { Text("Model tùy chỉnh chưa xác thực") },
                        text = {
                            Text("File ${file.name} không khớp mã SHA-256 có sẵn trong danh mục.\nSHA-256: ${sha.take(16)}...\nBạn vẫn muốn nạp file này?")
                        },
                        confirmButton = {
                            Button(onClick = {
                                pendingCustomModel = null
                                app.appScope.launch(Dispatchers.IO) {
                                    val ok = app.modelsViewModel.activateLocalModel(
                                        modelId = file.nameWithoutExtension,
                                        filePath = file.absolutePath,
                                        fileSizeBytes = file.length(),
                                        shaVerified = false
                                    )
                                    if (ok) app.chatViewModel.setActiveModel(file.name, true)
                                }
                            }) { Text("Nạp model") }
                        },
                        dismissButton = {
                            TextButton(onClick = {
                                file.delete()
                                pendingCustomModel = null
                            }) { Text("Hủy & xóa") }
                        }
                    )
                }
            }
        }
    }

    private fun observeDownloads() {
        val modelsDir = File(filesDir, "models").apply { mkdirs() }
        val handledSuccessIds = mutableSetOf<UUID>()

        lifecycleScope.launch {
            WorkManager.getInstance(this@MainActivity)
                .getWorkInfosByTagFlow(DOWNLOAD_WORK_TAG)
                .collect { infos ->
                    for (info in infos) {
                        val modelId = info.tags
                            .firstOrNull { it.startsWith(MODEL_TAG_PREFIX) }
                            ?.removePrefix(MODEL_TAG_PREFIX)
                            ?: info.progress.getString(ModelDownloadWorker.KEY_MODEL_ID)
                            ?: info.outputData.getString(ModelDownloadWorker.KEY_MODEL_ID)
                            ?: continue

                        when (info.state) {
                            WorkInfo.State.ENQUEUED, WorkInfo.State.BLOCKED -> {
                                app.modelsViewModel.updateDownloadState(
                                    modelId,
                                    ModelDownloadState.Downloading(
                                        progressPct = 0,
                                        downloadedBytes = 0L,
                                        totalBytes = app.catalogRepo.allModels()
                                            .firstOrNull { it.modelId == modelId }?.sizeBytes ?: 0L,
                                        speedMbps = 0.0
                                    )
                                )
                            }
                            WorkInfo.State.RUNNING -> {
                                val pct = info.progress.getInt(ModelDownloadWorker.KEY_PROGRESS_PCT, 0)
                                val downloaded = info.progress.getLong(ModelDownloadWorker.KEY_DOWNLOADED_BYTES, 0L)
                                val speed = info.progress.getDouble(ModelDownloadWorker.KEY_SPEED_MBPS, 0.0)
                                val total = app.catalogRepo.allModels()
                                    .firstOrNull { it.modelId == modelId }?.sizeBytes ?: 0L
                                app.modelsViewModel.updateDownloadState(
                                    modelId,
                                    ModelDownloadState.Downloading(pct, downloaded, total, speed)
                                )
                            }
                            WorkInfo.State.SUCCEEDED -> {
                                app.modelsViewModel.updateDownloadState(modelId, ModelDownloadState.Idle)
                                if (handledSuccessIds.add(info.id)) {
                                    withContext(Dispatchers.IO) {
                                        app.modelsViewModel.refreshInstalledFiles(modelsDir)
                                        if (!app.llmEngine.isLoaded) {
                                            val file = File(modelsDir, "$modelId.gguf")
                                            if (file.exists()) {
                                                val item = app.catalogRepo.allModels().firstOrNull { it.modelId == modelId }
                                                val ok = app.modelsViewModel.activateLocalModel(
                                                    modelId = modelId,
                                                    filePath = file.absolutePath,
                                                    fileSizeBytes = file.length(),
                                                    shaVerified = true
                                                )
                                                if (ok) {
                                                    app.chatViewModel.setActiveModel(item?.displayName ?: modelId, true)
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            WorkInfo.State.FAILED -> {
                                val err = info.outputData.getString(ModelDownloadWorker.KEY_ERROR)
                                    ?: "Tải model thất bại."
                                app.modelsViewModel.updateDownloadState(modelId, ModelDownloadState.Failed(err))
                            }
                            WorkInfo.State.CANCELLED -> {
                                app.modelsViewModel.updateDownloadState(modelId, ModelDownloadState.Idle)
                            }
                        }
                    }
                }
        }
    }

    private fun queryDisplayName(uri: Uri): String {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) return c.getString(0) ?: "document"
        }
        return "document"
    }

    private fun hasPdfMagic(file: File): Boolean {
        if (!file.exists() || file.length() < 5L) return false
        val header = ByteArray(5)
        FileInputStream(file).use { if (it.read(header) < 5) return false }
        return String(header, Charsets.US_ASCII) == "%PDF-"
    }

    private fun handleImportDocument(uri: Uri) {
        val rawName = queryDisplayName(uri)
        val fileName = LocalGgufImporter.sanitizeFileName(rawName)
        val mime = contentResolver.getType(uri) ?: ""
        val ext = fileName.substringAfterLast('.', "").lowercase()
        val docId = "doc-${UUID.randomUUID()}"

        app.appScope.launch(Dispatchers.IO) {
            try {
                val isPdf = ext == "pdf" || mime.equals("application/pdf", ignoreCase = true)
                val result: ParseResult = if (isPdf) {
                    val tempFile = File(cacheDir, "$docId.pdf")
                    val input = contentResolver.openInputStream(uri)
                        ?: return@launch
                    input.use { stream -> FileOutputStream(tempFile).use { out -> stream.copyTo(out) } }
                    try {
                        if (!hasPdfMagic(tempFile)) {
                            ParseResult.Error("File $fileName không phải PDF hợp lệ.")
                        } else {
                            PdfDocumentParser(app.chunker) {
                                PDDocument.load(tempFile, MemoryUsageSetting.setupTempFileOnly()).use { pdf ->
                                    val stripper = PDFTextStripper()
                                    (1..pdf.numberOfPages).map { p ->
                                        stripper.startPage = p
                                        stripper.endPage = p
                                        stripper.getText(pdf) ?: ""
                                    }
                                }
                            }.parsePages(docId, fileName)
                        }
                    } finally {
                        tempFile.delete()
                    }
                } else {
                    val text = contentResolver.openInputStream(uri)?.bufferedReader(Charsets.UTF_8)?.readText() ?: ""
                    if (ext == "md" || ext == "markdown" || mime.contains("markdown")) {
                        MarkdownDocumentParser(app.chunker).parseContent(text, docId, fileName)
                    } else {
                        TxtDocumentParser(app.chunker).parseContent(text, docId, fileName)
                    }
                }

                withContext(Dispatchers.Main) {
                    when (result) {
                        is ParseResult.NoExtractableText -> app.knowledgeViewModel.reportScannedPdfNotice(fileName)
                        is ParseResult.Error -> app.knowledgeViewModel.reportScannedPdfNotice(fileName)
                        is ParseResult.Success -> {
                            val item = KnowledgeItemUi(
                                documentId = docId,
                                title = fileName.substringBeforeLast('.'),
                                sourceName = fileName,
                                isNote = false,
                                pageCount = result.pageCount,
                                chunkCount = result.chunks.size,
                                status = "Đã lập chỉ mục"
                            )
                            withContext(Dispatchers.IO) {
                                app.database.documentDao().upsert(
                                    com.localmind.app.data.db.DocumentEntity(
                                        documentId = item.documentId,
                                        title = item.title,
                                        sourceName = item.sourceName,
                                        mimeType = if (isPdf) "application/pdf" else if (ext == "md") "text/markdown" else "text/plain",
                                        isNote = false,
                                        pageCount = item.pageCount,
                                        chunkCount = item.chunkCount,
                                        status = item.status
                                    )
                                )
                                app.database.chunkDao().insertAll(
                                    result.chunks.map { ch ->
                                        com.localmind.app.data.db.ChunkEntity(
                                            ch.chunkId, ch.documentId, ch.sourceName, ch.chunkIndex,
                                            ch.contentRaw, ch.contentNormalized, ch.pageNumber, ch.headingPath
                                        )
                                    }
                                )
                            }
                            app.knowledgeViewModel.setItems(app.knowledgeViewModel.uiState.value.items + item)
                        }
                    }
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    app.knowledgeViewModel.reportScannedPdfNotice("$fileName (lỗi: ${e.message})")
                }
            }
        }
    }

    private fun handleImportGguf(uri: Uri) {
        val safeName = LocalGgufImporter.sanitizeFileName(queryDisplayName(uri))
        val modelsDir = File(filesDir, "models").apply { mkdirs() }
        val partFile = File(modelsDir, "$safeName.part")
        val destFile = File(modelsDir, safeName)

        app.appScope.launch(Dispatchers.IO) {
            try {
                val input = contentResolver.openInputStream(uri)
                    ?: throw IllegalStateException("Không mở được file đã chọn.")
                input.use { stream -> FileOutputStream(partFile).use { out -> stream.copyTo(out) } }

                if (!LocalGgufImporter.hasGgufMagic(partFile)) {
                    partFile.delete()
                    withContext(Dispatchers.Main) {
                        app.modelsViewModel.setStatusMessage("File $safeName không đúng định dạng GGUF.")
                    }
                    return@launch
                }

                // Avoid overwriting an actively mmap'd model file
                if (app.llmEngine.activeModelPath == destFile.absolutePath) {
                    app.llmEngine.unloadModel()
                }
                if (destFile.exists()) destFile.delete()
                if (!partFile.renameTo(destFile)) {
                    throw IllegalStateException("Không thể lưu file GGUF vào bộ nhớ ứng dụng.")
                }

                val importer = LocalGgufImporter(app.catalogRepo)
                when (val res = importer.verifyImportedFile(destFile)) {
                    is ImportResult.Verified -> {
                        val canonicalFile = File(modelsDir, "${res.catalogItem.modelId}.gguf")
                        if (canonicalFile.absolutePath != destFile.absolutePath) {
                            if (app.llmEngine.activeModelPath == canonicalFile.absolutePath) {
                                app.llmEngine.unloadModel()
                            }
                            if (canonicalFile.exists()) canonicalFile.delete()
                            destFile.renameTo(canonicalFile)
                        }
                        val finalFile = if (canonicalFile.exists()) canonicalFile else destFile
                        app.modelsViewModel.refreshInstalledFiles(modelsDir)
                        val ok = app.modelsViewModel.activateLocalModel(
                            modelId = res.catalogItem.modelId,
                            filePath = finalFile.absolutePath,
                            fileSizeBytes = finalFile.length(),
                            shaVerified = true
                        )
                        if (ok) app.chatViewModel.setActiveModel(res.catalogItem.displayName, true)
                    }
                    is ImportResult.UnverifiedCustom -> {
                        app.modelsViewModel.refreshInstalledFiles(modelsDir)
                        withContext(Dispatchers.Main) {
                            pendingCustomModel = res.file to res.sha256
                        }
                    }
                    is ImportResult.Failed -> {
                        withContext(Dispatchers.Main) {
                            app.chatViewModel.setActiveModel(res.reason, false)
                            app.modelsViewModel.setStatusMessage(res.reason)
                        }
                    }
                }
            } catch (e: Exception) {
                partFile.delete()
                withContext(Dispatchers.Main) {
                    app.modelsViewModel.setStatusMessage("Lỗi import: ${e.message}")
                }
            }
        }
    }

    private fun enqueueDownload(modelId: String) {
        val item = app.catalogRepo.allModels().firstOrNull { it.modelId == modelId } ?: return
        val ext = if (item.role == "embedder") "onnx" else "gguf"
        val dest = File(File(filesDir, "models").apply { mkdirs() }, "${item.modelId}.$ext")
        app.modelsViewModel.updateDownloadState(
            modelId,
            ModelDownloadState.Downloading(0, 0L, item.sizeBytes, 0.0)
        )
        val req = OneTimeWorkRequestBuilder<ModelDownloadWorker>()
            .addTag(DOWNLOAD_WORK_TAG)
            .addTag(modelTag(modelId))
            .setInputData(
                workDataOf(
                    ModelDownloadWorker.KEY_URL to item.downloadUrl,
                    ModelDownloadWorker.KEY_DEST_PATH to dest.absolutePath,
                    ModelDownloadWorker.KEY_EXPECTED_SHA256 to item.sha256,
                    ModelDownloadWorker.KEY_TOTAL_BYTES to item.sizeBytes,
                    ModelDownloadWorker.KEY_MODEL_ID to item.modelId,
                    ModelDownloadWorker.KEY_DISPLAY_NAME to item.displayName
                )
            )
            .build()
        WorkManager.getInstance(this).enqueueUniqueWork(modelId, ExistingWorkPolicy.KEEP, req)
    }

    private fun cancelDownload(modelId: String) {
        WorkManager.getInstance(this).cancelUniqueWork(modelId)
        app.appScope.launch(Dispatchers.IO) {
            val modelsDir = File(filesDir, "models")
            File(modelsDir, "$modelId.gguf.part").delete()
            app.modelsViewModel.updateDownloadState(modelId, ModelDownloadState.Idle)
            app.modelsViewModel.setStatusMessage("Đã hủy tải $modelId.")
        }
    }

    private fun activateInstalledModel(modelId: String) {
        val modelsDir = File(filesDir, "models")
        val file = File(modelsDir, "$modelId.gguf")
        if (!file.exists()) {
            app.modelsViewModel.refreshInstalledFiles(modelsDir)
            app.modelsViewModel.setStatusMessage("Không tìm thấy file $modelId.gguf trên máy.")
            return
        }
        val item = app.catalogRepo.allModels().firstOrNull { it.modelId == modelId }
        app.appScope.launch(Dispatchers.IO) {
            val ok = app.modelsViewModel.activateLocalModel(
                modelId = modelId,
                filePath = file.absolutePath,
                fileSizeBytes = file.length(),
                shaVerified = item != null && !item.hasPlaceholderSha
            )
            if (ok) {
                app.chatViewModel.setActiveModel(item?.displayName ?: modelId, true)
            }
        }
    }

    private fun deleteInstalledModel(modelId: String) {
        val modelsDir = File(filesDir, "models")
        app.appScope.launch(Dispatchers.IO) {
            app.modelsViewModel.deleteInstalledModel(
                modelId = modelId,
                modelsDir = modelsDir,
                onUnloaded = { app.chatViewModel.setActiveModel("Chưa nạp model", false) }
            )
        }
    }

    companion object {
        const val DOWNLOAD_WORK_TAG = "localmind_model_download"
        const val MODEL_TAG_PREFIX = "model:"
        fun modelTag(modelId: String): String = "$MODEL_TAG_PREFIX$modelId"
    }
}
