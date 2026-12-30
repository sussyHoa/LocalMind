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
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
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
                                        modelId = file.name,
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
                        app.chatViewModel.setActiveModel(app.chatViewModel.uiState.value.activeModelLabel, app.llmEngine.isLoaded)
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
                        val ok = app.modelsViewModel.activateLocalModel(
                            modelId = res.catalogItem.modelId,
                            filePath = res.file.absolutePath,
                            fileSizeBytes = res.file.length(),
                            shaVerified = true
                        )
                        if (ok) app.chatViewModel.setActiveModel(res.catalogItem.displayName, true)
                    }
                    is ImportResult.UnverifiedCustom -> {
                        withContext(Dispatchers.Main) {
                            pendingCustomModel = res.file to res.sha256
                        }
                    }
                    is ImportResult.Failed -> {
                        withContext(Dispatchers.Main) {
                            app.chatViewModel.setActiveModel(res.reason, false)
                        }
                    }
                }
            } catch (e: Exception) {
                partFile.delete()
                withContext(Dispatchers.Main) {
                    app.chatViewModel.setActiveModel("Lỗi import: ${e.message}", app.llmEngine.isLoaded)
                }
            }
        }
    }

    private fun enqueueDownload(modelId: String) {
        val item = app.catalogRepo.allModels().firstOrNull { it.modelId == modelId } ?: return
        val ext = if (item.role == "embedder") "onnx" else "gguf"
        val dest = File(File(filesDir, "models").apply { mkdirs() }, "${item.modelId}.$ext")
        val req = OneTimeWorkRequestBuilder<ModelDownloadWorker>()
            .setInputData(
                workDataOf(
                    ModelDownloadWorker.KEY_URL to item.downloadUrl,
                    ModelDownloadWorker.KEY_DEST_PATH to dest.absolutePath,
                    ModelDownloadWorker.KEY_EXPECTED_SHA256 to item.sha256,
                    ModelDownloadWorker.KEY_TOTAL_BYTES to item.sizeBytes
                )
            )
            .build()
        WorkManager.getInstance(this).enqueueUniqueWork(modelId, ExistingWorkPolicy.KEEP, req)
    }
}
