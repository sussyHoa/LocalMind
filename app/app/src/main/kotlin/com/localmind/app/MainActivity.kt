package com.localmind.app

import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.unit.dp
import com.localmind.app.core.CrashLogger
import com.localmind.app.data.download.ImportResult
import com.localmind.app.data.download.LocalGgufImporter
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
    private var lastCrashLog by mutableStateOf<String?>(null)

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
        lastCrashLog = CrashLogger.consumeLastCrash(filesDir)

        setContent {
            LocalMindTheme {
                val modelsState by app.modelsViewModel.uiState.collectAsState()

                LocalMindApp(
                    isSupportedDevice = modelsState.profile.isSupported,
                    chatViewModel = app.chatViewModel,
                    knowledgeViewModel = app.knowledgeViewModel,
                    modelsViewModel = app.modelsViewModel,
                    onCreateNote = { title, body ->
                        app.appScope.launch(Dispatchers.IO) {
                            app.knowledgeViewModel.saveMarkdownNote(title, body)
                        }
                    },
                    onUpdateNote = { docId, title, body ->
                        app.appScope.launch(Dispatchers.IO) {
                            app.knowledgeViewModel.saveMarkdownNote(title, body, existingId = docId)
                        }
                    },
                    onDeleteKnowledgeItem = { docId ->
                        app.appScope.launch(Dispatchers.IO) {
                            app.knowledgeViewModel.deleteDocument(docId)
                            val focused = app.chatViewModel.uiState.value.ragScope
                            if (focused is com.localmind.app.domain.RagScope.SelectedDocs && docId in focused.documentIds) {
                                app.chatViewModel.clearDocumentFocus()
                            }
                        }
                    },
                    onLoadDocumentPreview = { item ->
                        withContext(Dispatchers.IO) {
                            val chunks = app.database.chunkDao().getByDocumentId(item.documentId, limit = 12)
                            chunks.joinToString("\n\n") { it.contentRaw }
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
                    onToggleShowTechMetrics = { show ->
                        app.modelsViewModel.setShowTechMetrics(show)
                        app.saveShowTechMetrics(show)
                    },
                    onReloadActiveModel = {
                        val modelsDir = File(filesDir, "models")
                        app.appScope.launch(Dispatchers.IO) {
                            app.modelsViewModel.reloadActiveModel(modelsDir) { label, loaded ->
                                app.chatViewModel.setActiveModel(label, loaded)
                            }
                        }
                    },
                    onRunBenchmark = {
                        app.appScope.launch(Dispatchers.IO) {
                            app.modelsViewModel.runBenchmark(
                                isChatGenerating = app.chatViewModel.uiState.value.isGenerating
                            )
                        }
                    }
                )

                modelsState.pendingCustomModel?.let { (file, sha) ->
                    AlertDialog(
                        onDismissRequest = {
                            file.delete()
                            app.modelsViewModel.setPendingCustomModel(null)
                        },
                        title = { Text("Model tùy chỉnh chưa xác thực") },
                        text = {
                            Text("File ${file.name} không nằm trong danh mục mặc định.\nSHA-256: ${sha.take(16)}...\nBạn vẫn muốn dùng file này?")
                        },
                        confirmButton = {
                            Button(onClick = {
                                app.modelsViewModel.setPendingCustomModel(null)
                                app.appScope.launch(Dispatchers.IO) {
                                    val ok = app.modelsViewModel.activateLocalModel(
                                        modelId = file.nameWithoutExtension,
                                        filePath = file.absolutePath,
                                        fileSizeBytes = file.length(),
                                        shaVerified = false
                                    )
                                    if (ok) {
                                        app.saveLastActiveModelId(file.nameWithoutExtension)
                                        app.chatViewModel.setActiveModel(file.name, true)
                                    }
                                }
                            }) { Text("Nạp model") }
                        },
                        dismissButton = {
                            TextButton(onClick = {
                                file.delete()
                                app.modelsViewModel.setPendingCustomModel(null)
                            }) { Text("Hủy & xóa") }
                        }
                    )
                }

                lastCrashLog?.let { crashText ->
                    var showDetails by remember { mutableStateOf(false) }
                    val clipboard = LocalClipboardManager.current
                    AlertDialog(
                        onDismissRequest = { lastCrashLog = null },
                        title = { Text("Ứng dụng vừa gặp sự cố") },
                        text = {
                            Column {
                                Text(
                                    "Lần mở trước ứng dụng đã bị đóng đột ngột. Bạn có thể sao chép báo cáo lỗi để gửi nhà phát triển.",
                                    style = MaterialTheme.typography.bodyMedium
                                )
                                Spacer(Modifier.height(8.dp))
                                TextButton(onClick = { showDetails = !showDetails }) {
                                    Text(if (showDetails) "Ẩn chi tiết kỹ thuật" else "Xem chi tiết kỹ thuật")
                                }
                                AnimatedVisibility(visible = showDetails) {
                                    Text(
                                        text = crashText,
                                        style = MaterialTheme.typography.bodySmall,
                                        modifier = Modifier
                                            .heightIn(max = 220.dp)
                                            .verticalScroll(rememberScrollState())
                                    )
                                }
                            }
                        },
                        confirmButton = {
                            Button(onClick = {
                                clipboard.setText(AnnotatedString(crashText))
                                lastCrashLog = null
                            }) { Text("Sao chép & đóng") }
                        },
                        dismissButton = {
                            TextButton(onClick = { lastCrashLog = null }) { Text("Đóng") }
                        }
                    )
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

    private fun readBoundedText(uri: Uri, maxBytes: Int = MAX_TEXT_IMPORT_BYTES): String {
        val stream = contentResolver.openInputStream(uri) ?: return ""
        return stream.use { input ->
            val buf = ByteArray(maxBytes + 1)
            var total = 0
            while (total < buf.size) {
                val n = input.read(buf, total, buf.size - total)
                if (n <= 0) break
                total += n
            }
            if (total > maxBytes) {
                throw IllegalArgumentException("File văn bản vượt quá giới hạn 5 MB.")
            }
            String(buf, 0, total, Charsets.UTF_8)
        }
    }

    private fun handleImportDocument(uri: Uri) {
        val rawName = queryDisplayName(uri)
        val fileName = LocalGgufImporter.sanitizeFileName(rawName)
        val mime = contentResolver.getType(uri) ?: ""
        val ext = fileName.substringAfterLast('.', "").lowercase()
        val docId = "doc-${UUID.randomUUID()}"

        app.appScope.launch(Dispatchers.IO) {
            app.knowledgeViewModel.setIndexing(true)
            try {
                val isPdf = ext == "pdf" || mime.equals("application/pdf", ignoreCase = true)
                val result: ParseResult = if (isPdf) {
                    val tempFile = File(cacheDir, "$docId.pdf")
                    val input = contentResolver.openInputStream(uri)
                        ?: run {
                            app.knowledgeViewModel.reportError("Không mở được file đã chọn.")
                            return@launch
                        }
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
                    val text = readBoundedText(uri)
                    if (ext == "md" || ext == "markdown" || mime.contains("markdown")) {
                        MarkdownDocumentParser(app.chunker).parseContent(text, docId, fileName)
                    } else {
                        TxtDocumentParser(app.chunker).parseContent(text, docId, fileName)
                    }
                }

                when (result) {
                    is ParseResult.NoExtractableText -> {
                        if (isPdf) app.knowledgeViewModel.reportScannedPdfNotice(fileName)
                        else app.knowledgeViewModel.reportError("File $fileName không có nội dung văn bản.")
                    }
                    is ParseResult.Error -> app.knowledgeViewModel.reportError(result.message)
                    is ParseResult.Success -> {
                        val item = KnowledgeItemUi(
                            documentId = docId,
                            title = fileName.substringBeforeLast('.'),
                            sourceName = fileName,
                            isNote = false,
                            pageCount = result.pageCount,
                            chunkCount = result.chunks.size,
                            status = "Sẵn sàng"
                        )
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
                        app.knowledgeViewModel.setItems(app.knowledgeViewModel.uiState.value.items + item)
                        app.knowledgeViewModel.setIndexing(false)
                    }
                }
            } catch (e: Exception) {
                app.knowledgeViewModel.reportError("Không thể nhập $fileName: ${e.message ?: "lỗi đọc file"}")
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
                    app.modelsViewModel.setStatusMessage("File $safeName không đúng định dạng GGUF.")
                    return@launch
                }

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
                        if (ok) {
                            app.saveLastActiveModelId(res.catalogItem.modelId)
                            app.chatViewModel.setActiveModel(res.catalogItem.displayName, true)
                        }
                    }
                    is ImportResult.UnverifiedCustom -> {
                        app.modelsViewModel.refreshInstalledFiles(modelsDir)
                        app.modelsViewModel.setPendingCustomModel(res.file to res.sha256)
                    }
                    is ImportResult.Failed -> {
                        app.chatViewModel.setActiveModel(res.reason, false)
                        app.modelsViewModel.setStatusMessage(res.reason)
                    }
                }
            } catch (e: Exception) {
                partFile.delete()
                app.modelsViewModel.setStatusMessage("Lỗi import: ${e.message}")
            }
        }
    }

    private fun enqueueDownload(modelId: String) {
        val item = app.catalogRepo.allModels().firstOrNull { it.modelId == modelId } ?: return
        val modelsDir = File(filesDir, "models").apply { mkdirs() }
        app.modelsViewModel.updateDownloadState(
            modelId,
            ModelDownloadState.Downloading(0, 0L, item.sizeBytes, 0.0)
        )
        app.downloadManager.startDownload(
            scope = app.appScope,
            item = item,
            modelsDir = modelsDir,
            onProgress = { pct, downloaded, total, speed ->
                app.modelsViewModel.updateDownloadState(
                    modelId,
                    ModelDownloadState.Downloading(pct, downloaded, total, speed)
                )
            },
            onVerifying = {
                app.modelsViewModel.updateDownloadState(modelId, ModelDownloadState.Verifying)
            },
            onSuccess = { destFile ->
                app.modelsViewModel.updateDownloadState(modelId, ModelDownloadState.Idle)
                app.modelsViewModel.refreshInstalledFiles(modelsDir)
                if (!app.llmEngine.isLoaded) {
                    val ok = app.modelsViewModel.activateLocalModel(
                        modelId = modelId,
                        filePath = destFile.absolutePath,
                        fileSizeBytes = destFile.length(),
                        shaVerified = true
                    )
                    if (ok) {
                        app.saveLastActiveModelId(modelId)
                        app.chatViewModel.setActiveModel(item.displayName, true)
                    }
                } else {
                    app.modelsViewModel.setStatusMessage("Đã tải xong ${item.displayName}.")
                }
            },
            onError = { error ->
                app.modelsViewModel.updateDownloadState(modelId, ModelDownloadState.Failed(error))
                app.modelsViewModel.setStatusMessage("Lỗi tải: $error")
            }
        )
    }

    private fun cancelDownload(modelId: String) {
        val modelsDir = File(filesDir, "models")
        app.downloadManager.cancelDownload(modelId, modelsDir)
        app.modelsViewModel.updateDownloadState(modelId, ModelDownloadState.Idle)
        app.modelsViewModel.setStatusMessage("Đã hủy tải.")
    }

    private fun activateInstalledModel(modelId: String) {
        val modelsDir = File(filesDir, "models")
        val file = File(modelsDir, "$modelId.gguf")
        if (!file.exists()) {
            app.modelsViewModel.refreshInstalledFiles(modelsDir)
            app.modelsViewModel.setStatusMessage("Không tìm thấy file model trên máy.")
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
                app.saveLastActiveModelId(modelId)
                app.chatViewModel.setActiveModel(item?.displayName ?: modelId, true)
            }
        }
    }

    private fun deleteInstalledModel(modelId: String) {
        val modelsDir = File(filesDir, "models")
        app.appScope.launch(Dispatchers.IO) {
            if (app.getLastActiveModelId() == modelId) {
                app.saveLastActiveModelId(null)
            }
            app.modelsViewModel.deleteInstalledModel(
                modelId = modelId,
                modelsDir = modelsDir,
                onUnloaded = { app.chatViewModel.setActiveModel("Chưa có trợ lý AI", false) }
            )
        }
    }

    companion object {
        private const val MAX_TEXT_IMPORT_BYTES = 5 * 1024 * 1024
    }
}
