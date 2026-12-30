package com.localmind.app

import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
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
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.text.PDFTextStripper
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    private lateinit var app: LocalMindApplication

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
            }
        }
    }

    private fun queryDisplayName(uri: Uri): String {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) return c.getString(0) ?: "document"
        }
        return "document"
    }

    private fun handleImportDocument(uri: Uri) {
        val fileName = queryDisplayName(uri)
        val ext = fileName.substringAfterLast('.', "").lowercase()
        val docId = "doc-${UUID.randomUUID()}"

        app.appScope.launch(Dispatchers.IO) {
            val result: ParseResult = when (ext) {
                "pdf" -> {
                    val tempFile = File(cacheDir, "$docId.pdf")
                    contentResolver.openInputStream(uri)?.use { input ->
                        FileOutputStream(tempFile).use { out -> input.copyTo(out) }
                    }
                    try {
                        PdfDocumentParser(app.chunker) {
                            PDDocument.load(tempFile).use { pdf ->
                                val stripper = PDFTextStripper()
                                (1..pdf.numberOfPages).map { p ->
                                    stripper.startPage = p
                                    stripper.endPage = p
                                    stripper.getText(pdf) ?: ""
                                }
                            }
                        }.parsePages(docId, fileName)
                    } finally {
                        tempFile.delete()
                    }
                }
                "md", "markdown" -> {
                    val text = contentResolver.openInputStream(uri)?.bufferedReader(Charsets.UTF_8)?.readText() ?: ""
                    MarkdownDocumentParser(app.chunker).parseContent(text, docId, fileName)
                }
                else -> {
                    val text = contentResolver.openInputStream(uri)?.bufferedReader(Charsets.UTF_8)?.readText() ?: ""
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
                                    mimeType = ext,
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
        }
    }

    private fun handleImportGguf(uri: Uri) {
        val fileName = queryDisplayName(uri)
        val modelsDir = File(filesDir, "models").apply { mkdirs() }
        val destFile = File(modelsDir, fileName)

        app.appScope.launch(Dispatchers.IO) {
            contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(destFile).use { out -> input.copyTo(out) }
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
                    val ok = app.modelsViewModel.activateLocalModel(
                        modelId = fileName,
                        filePath = res.file.absolutePath,
                        fileSizeBytes = res.file.length(),
                        shaVerified = false
                    )
                    if (ok) app.chatViewModel.setActiveModel(fileName, true)
                }
                is ImportResult.Failed -> Unit
            }
        }
    }

    private fun enqueueDownload(modelId: String) {
        val item = app.catalogRepo.allModels().firstOrNull { it.modelId == modelId } ?: return
        val dest = File(File(filesDir, "models").apply { mkdirs() }, "${item.modelId}.gguf")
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
        WorkManager.getInstance(this).enqueue(req)
    }
}
